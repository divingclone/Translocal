package download

import (
	"bytes"
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type fakeHub struct {
	files      map[string][]byte
	served     atomic.Int64
	failAfter  atomic.Int64 // drop the connection after this many bytes once, if > 0
	missing    atomic.Bool  // answer 404 for the second chunk of the weights
	corruptOne atomic.Bool  // serve one wrong byte
}

func newFakeHub(t *testing.T) (*fakeHub, *httptest.Server) {
	big := make([]byte, 2*chunkSize+12345)
	rand.New(rand.NewSource(1)).Read(big)
	h := &fakeHub{files: map[string][]byte{
		"config.json":       []byte(`{"architectures":["X"]}`),
		"model.safetensors": big,
		"README.md":         []byte("docs"),
	}}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/org/repo/tree/rev", func(w http.ResponseWriter, r *http.Request) {
		var entries []map[string]any
		for name, data := range h.files {
			e := map[string]any{"type": "file", "path": name, "size": len(data)}
			if strings.HasSuffix(name, ".safetensors") {
				sum := sha256.Sum256(data)
				e["oid"] = "pointer-sha1"
				e["lfs"] = map[string]any{"oid": hex.EncodeToString(sum[:]), "size": len(data)}
			} else {
				s := sha1.New()
				fmt.Fprintf(s, "blob %d\x00", len(data))
				s.Write(data)
				e["oid"] = hex.EncodeToString(s.Sum(nil))
			}
			entries = append(entries, e)
		}
		json.NewEncoder(w).Encode(entries)
	})
	mux.HandleFunc("/org/repo/resolve/rev/", func(w http.ResponseWriter, r *http.Request) {
		name := strings.TrimPrefix(r.URL.Path, "/org/repo/resolve/rev/")
		data, ok := h.files[name]
		if !ok {
			http.NotFound(w, r)
			return
		}
		if h.missing.Load() && name == "model.safetensors" && strings.HasPrefix(r.Header.Get("Range"), fmt.Sprintf("bytes=%d-", 2*chunkSize)) {
			time.Sleep(300 * time.Millisecond) // let the other chunks finish first
			http.NotFound(w, r)
			return
		}
		if h.corruptOne.Load() && name == "model.safetensors" {
			data = append([]byte(nil), data...)
			data[len(data)-1] ^= 0xFF
		}
		if name == "model.safetensors" {
			if limit := h.failAfter.Swap(0); limit > 0 {
				w.Header().Set("Content-Length", fmt.Sprint(chunkSize))
				w.WriteHeader(http.StatusPartialContent)
				w.Write(data[:limit])
				h.served.Add(limit)
				panic(http.ErrAbortHandler) // drop the connection mid-body
			}
		}
		cw := &countWriter{ResponseWriter: w, n: &h.served}
		http.ServeContent(cw, r, name, time.Time{}, bytes.NewReader(data))
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return h, srv
}

type countWriter struct {
	http.ResponseWriter
	n *atomic.Int64
}

func (c *countWriter) Write(p []byte) (int, error) {
	n, err := c.ResponseWriter.Write(p)
	c.n.Add(int64(n))
	return n, err
}

func TestFetchVerifiesAndPublishes(t *testing.T) {
	hub, srv := newFakeHub(t)
	src := Source{"fake", srv.URL}
	client := srv.Client()
	ctx := context.Background()
	files, err := ListFiles(ctx, client, src, "org/repo", "rev")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 2 {
		t.Fatalf("README must be skipped, got %+v", files)
	}
	dest := filepath.Join(t.TempDir(), "models", "m")
	hub.failAfter.Store(1000) // one dropped connection is retried transparently
	var last Progress
	err = Fetch(ctx, client, src, "org/repo", "rev", files, dest, func(p Progress) { last = p })
	if err != nil {
		t.Fatal(err)
	}
	if last.Done != last.Total || last.Total != int64(len(hub.files["config.json"])+len(hub.files["model.safetensors"])) {
		t.Errorf("final progress %+v", last)
	}
	got, _ := os.ReadFile(filepath.Join(dest, "model.safetensors"))
	if !bytes.Equal(got, hub.files["model.safetensors"]) {
		t.Fatal("downloaded weights differ")
	}
	if err := Check(dest, "org/repo", "rev"); err != nil {
		t.Errorf("Check: %v", err)
	}
	if err := Check(dest, "org/repo", "other"); err == nil {
		t.Error("Check must reject another revision")
	}
	if err := Verify(ctx, dest); err != nil {
		t.Errorf("Verify: %v", err)
	}
	if _, err := os.Stat(dest + ".partial"); !os.IsNotExist(err) {
		t.Error("work folder left behind")
	}
}

func TestFetchResumes(t *testing.T) {
	hub, srv := newFakeHub(t)
	src := Source{"fake", srv.URL}
	ctx := context.Background()
	files, _ := ListFiles(ctx, srv.Client(), src, "org/repo", "rev")
	dest := filepath.Join(t.TempDir(), "m")
	hub.missing.Store(true)
	if err := Fetch(ctx, srv.Client(), src, "org/repo", "rev", files, dest, nil); err == nil {
		t.Fatal("expected the missing chunk to fail the download")
	}
	if Check(dest, "org/repo", "rev") == nil {
		t.Fatal("an interrupted download must not look complete")
	}
	hub.missing.Store(false)
	hub.served.Store(0)
	if err := Fetch(ctx, srv.Client(), src, "org/repo", "rev", files, dest, nil); err != nil {
		t.Fatal(err)
	}
	total := int64(len(hub.files["model.safetensors"]) + len(hub.files["config.json"]))
	if served := hub.served.Load(); served >= total {
		t.Errorf("resume re-downloaded everything: %d of %d bytes", served, total)
	}
	if err := Verify(ctx, dest); err != nil {
		t.Error(err)
	}
}

func TestFetchRejectsCorruptFile(t *testing.T) {
	hub, srv := newFakeHub(t)
	src := Source{"fake", srv.URL}
	ctx := context.Background()
	files, _ := ListFiles(ctx, srv.Client(), src, "org/repo", "rev")
	hub.corruptOne.Store(true)
	err := Fetch(ctx, srv.Client(), src, "org/repo", "rev", files, filepath.Join(t.TempDir(), "m"), nil)
	if err == nil || !strings.Contains(err.Error(), "校验失败") {
		t.Errorf("want hash error, got %v", err)
	}
}

func TestParseProxyServer(t *testing.T) {
	cases := map[string]string{
		"127.0.0.1:10808": "http://127.0.0.1:10808",
		"http=10.0.0.1:8080;https=10.0.0.1:8443;socks=10.0.0.1:1080": "http://10.0.0.1:8443",
		"socks=127.0.0.1:1080": "socks5://127.0.0.1:1080",
		"":                     "",
	}
	for in, want := range cases {
		got := ""
		if u := parseProxyServer(in); u != nil {
			got = u.String()
		}
		if got != want {
			t.Errorf("parseProxyServer(%q) = %q, want %q", in, got, want)
		}
	}
}

// TestRealRepositories lists the pinned model repositories on Hugging Face.
// It needs network access, so it only runs with TRANSLOCAL_NETWORK_TESTS=1.
func TestRealRepositories(t *testing.T) {
	if os.Getenv("TRANSLOCAL_NETWORK_TESTS") == "" {
		t.Skip("set TRANSLOCAL_NETWORK_TESTS=1 to query Hugging Face")
	}
	files, err := ListFiles(context.Background(), NewClient(), HuggingFace, "IndexTeam/Index-Translate-2B-FP4", "bf49b475ce2b75307f4da835a9d2e06758a6f040")
	if err != nil {
		t.Fatal(err)
	}
	var total int64
	for _, f := range files {
		t.Logf("%-32s %12d %s%s", f.Path, f.Size, f.SHA256, f.GitOID)
		total += f.Size
	}
	if total < 3e9 {
		t.Errorf("unexpectedly small checkpoint: %d bytes", total)
	}
}
