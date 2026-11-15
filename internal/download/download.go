// Package download fetches model checkpoints from Hugging Face or its
// mirror: pinned revisions, several connections per file, resumable, and
// every file verified against the hash Hugging Face publishes.
package download

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"translocal/internal/config"
)

// Source is a Hugging Face endpoint.
type Source struct {
	Name string
	URL  string
}

var (
	HuggingFace = Source{"Hugging Face", "https://huggingface.co"}
	HFMirror    = Source{"HF-Mirror 国内镜像", "https://hf-mirror.com"}
)

// NewClient returns the HTTP client for downloads. It honours proxy
// environment variables and the Windows system proxy.
func NewClient() *http.Client {
	return &http.Client{Transport: &http.Transport{
		Proxy:                 proxy,
		MaxIdleConnsPerHost:   connections * 2,
		ResponseHeaderTimeout: 30 * time.Second,
		IdleConnTimeout:       90 * time.Second,
	}}
}

// Pick resolves the mirror setting. "auto" uses Hugging Face when it
// answers within a few seconds and the mirror otherwise.
func Pick(ctx context.Context, client *http.Client, setting string) Source {
	switch setting {
	case "huggingface":
		return HuggingFace
	case "hf-mirror":
		return HFMirror
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodHead, HuggingFace.URL+"/api/models/IndexTeam/Index-Translate-2B", nil)
	resp, err := client.Do(req)
	if err != nil {
		return HFMirror
	}
	resp.Body.Close()
	if resp.StatusCode >= 500 {
		return HFMirror
	}
	return HuggingFace
}

// File is one file of a checkpoint with the hash Hugging Face publishes:
// SHA-256 for large (LFS) files, the git blob SHA-1 for small ones.
type File struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256,omitempty"`
	GitOID string `json:"gitOid,omitempty"`
}

// needed reports whether a repository file is required to run the model;
// documentation, licences and quantization recipes are skipped.
func needed(p string) bool {
	if strings.Contains(p, "/") {
		return false
	}
	switch path.Ext(p) {
	case ".json", ".jinja", ".safetensors", ".model", ".tiktoken":
		return true
	}
	return p == "merges.txt" || p == "vocab.txt"
}

// ListFiles returns the files of repo at revision that are needed to run it.
func ListFiles(ctx context.Context, client *http.Client, src Source, repo, revision string) ([]File, error) {
	next := src.URL + "/api/models/" + repo + "/tree/" + revision + "?recursive=true"
	var files []File
	for next != "" {
		req, _ := http.NewRequestWithContext(ctx, http.MethodGet, next, nil)
		resp, err := client.Do(req)
		if err != nil {
			return nil, fmt.Errorf("无法连接 %s：%v。请检查网络，或在设置中切换下载源。", src.Name, err)
		}
		var entries []struct {
			Type string `json:"type"`
			Path string `json:"path"`
			Size int64  `json:"size"`
			OID  string `json:"oid"`
			LFS  *struct {
				OID  string `json:"oid"`
				Size int64  `json:"size"`
			} `json:"lfs"`
		}
		err = statusError(resp, src)
		if err == nil {
			err = json.NewDecoder(resp.Body).Decode(&entries)
		}
		resp.Body.Close()
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			if e.Type != "file" || !needed(e.Path) {
				continue
			}
			f := File{Path: e.Path, Size: e.Size, GitOID: e.OID}
			if e.LFS != nil {
				f.Size, f.SHA256, f.GitOID = e.LFS.Size, e.LFS.OID, ""
			}
			files = append(files, f)
		}
		next = nextPage(resp.Header.Get("Link"))
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%s 上的 %s 没有可用的模型文件。", src.Name, repo)
	}
	return files, nil
}

// nextPage extracts the rel="next" URL of a Link header.
func nextPage(link string) string {
	for _, part := range strings.Split(link, ",") {
		if strings.Contains(part, `rel="next"`) {
			if i, j := strings.Index(part, "<"), strings.Index(part, ">"); i >= 0 && j > i {
				return part[i+1 : j]
			}
		}
	}
	return ""
}

func statusError(resp *http.Response, src Source) error {
	switch {
	case resp.StatusCode < 300:
		return nil
	case resp.StatusCode == http.StatusNotFound:
		return fmt.Errorf("%s 上找不到该模型文件（HTTP 404），可能是镜像尚未同步，请稍后重试或切换下载源。", src.Name)
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		return fmt.Errorf("%s 拒绝访问（HTTP %d），请切换下载源后重试。", src.Name, resp.StatusCode)
	case resp.StatusCode == http.StatusTooManyRequests:
		return fmt.Errorf("%s 请求过于频繁（HTTP 429），请稍后重试。", src.Name)
	}
	return &retryable{fmt.Errorf("%s 返回 HTTP %d", src.Name, resp.StatusCode)}
}

// retryable marks transient failures worth retrying.
type retryable struct{ error }

func (r *retryable) Unwrap() error { return r.error }

// Progress reports a running download.
type Progress struct {
	Done, Total int64
	Speed       float64 // bytes per second over the last few seconds
}

// Marker is written into a finished model folder and identifies it.
type Marker struct {
	Repo     string    `json:"repo"`
	Revision string    `json:"revision"`
	Files    []File    `json:"files"`
	Finished time.Time `json:"finished"`
}

const markerName = "translocal.json"

// Check quickly confirms that dir holds a complete download of repo at
// revision, by the marker and file sizes. Verify re-hashes everything.
func Check(dir, repo, revision string) error {
	data, err := os.ReadFile(filepath.Join(dir, markerName))
	if err != nil {
		return errors.New("模型未下载")
	}
	var m Marker
	if json.Unmarshal(data, &m) != nil || m.Repo != repo || m.Revision != revision {
		return errors.New("模型版本不匹配，请重新下载")
	}
	for _, f := range m.Files {
		if st, err := os.Stat(filepath.Join(dir, f.Path)); err != nil || st.Size() != f.Size {
			return fmt.Errorf("模型文件 %s 缺失或不完整，请重新下载", f.Path)
		}
	}
	return nil
}

// Verify re-hashes every file of a finished download.
func Verify(ctx context.Context, dir string) error {
	data, err := os.ReadFile(filepath.Join(dir, markerName))
	if err != nil {
		return errors.New("模型未下载")
	}
	var m Marker
	if err := json.Unmarshal(data, &m); err != nil {
		return err
	}
	for _, f := range m.Files {
		if err := verifyFile(ctx, filepath.Join(dir, f.Path), f); err != nil {
			return err
		}
	}
	return nil
}

// connections is the number of parallel range requests per file; mirrors
// often limit the speed of a single connection.
const connections = 4

// chunkSize is the unit of parallel download and of resuming.
const chunkSize = 16 << 20

// Fetch downloads repo@revision into dest. Work happens in dest+".partial",
// which survives interruptions and is resumed on the next call; dest only
// appears once every file is verified.
func Fetch(ctx context.Context, client *http.Client, src Source, repo, revision string, files []File, dest string, progress func(Progress)) error {
	work := dest + ".partial"
	if err := os.MkdirAll(work, 0o755); err != nil {
		return err
	}
	var total int64
	for _, f := range files {
		total += f.Size
	}
	if free, err := freeDiskBytes(work); err == nil && free < uint64(total)+(1<<30) {
		return fmt.Errorf("磁盘空间不足：模型需要 %.1f GB，%s 所在磁盘只剩 %.1f GB。", float64(total)/(1<<30), filepath.Dir(dest), float64(free)/(1<<30))
	}
	d := &fetcher{client: client, src: src, repo: repo, revision: revision}
	stop := d.report(total, progress)
	defer stop()
	verified := readVerified(work)
	for _, f := range files {
		target := filepath.Join(work, f.Path)
		if v, ok := verified[f.Path]; ok && v == f.hash() {
			if st, err := os.Stat(target); err == nil && st.Size() == f.Size {
				d.done.Add(f.Size)
				continue
			}
		}
		if err := d.fetchFile(ctx, f, target); err != nil {
			return err
		}
		verified[f.Path] = f.hash()
		writeVerified(work, verified)
	}
	marker, _ := json.MarshalIndent(Marker{Repo: repo, Revision: revision, Files: files, Finished: time.Now()}, "", "  ")
	if err := config.WriteFileAtomic(filepath.Join(work, markerName), marker); err != nil {
		return err
	}
	os.Remove(filepath.Join(work, verifiedName))
	if err := os.RemoveAll(dest); err != nil {
		return err
	}
	return os.Rename(work, dest)
}

func (f File) hash() string { return f.SHA256 + f.GitOID }

const verifiedName = ".verified.json"

func readVerified(dir string) map[string]string {
	m := map[string]string{}
	if data, err := os.ReadFile(filepath.Join(dir, verifiedName)); err == nil {
		json.Unmarshal(data, &m)
	}
	return m
}

func writeVerified(dir string, m map[string]string) {
	data, _ := json.Marshal(m)
	config.WriteFileAtomic(filepath.Join(dir, verifiedName), data)
}

type fetcher struct {
	client         *http.Client
	src            Source
	repo, revision string
	done           atomic.Int64
}

// report calls progress four times a second until the returned func runs.
func (d *fetcher) report(total int64, progress func(Progress)) (stop func()) {
	if progress == nil {
		return func() {}
	}
	quit := make(chan struct{})
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		type point struct {
			at   time.Time
			done int64
		}
		var window []point
		tick := time.NewTicker(250 * time.Millisecond)
		defer tick.Stop()
		for {
			now, done := time.Now(), d.done.Load()
			window = append(window, point{now, done})
			for len(window) > 2 && now.Sub(window[0].at) > 5*time.Second {
				window = window[1:]
			}
			speed := 0.0
			if dt := now.Sub(window[0].at).Seconds(); dt > 0 {
				speed = float64(done-window[0].done) / dt
			}
			progress(Progress{Done: done, Total: total, Speed: speed})
			select {
			case <-quit:
				progress(Progress{Done: d.done.Load(), Total: total, Speed: speed})
				return
			case <-tick.C:
			}
		}
	}()
	return func() { close(quit); <-finished }
}

// fetchFile downloads one file in chunks over several connections into
// target+".part", verifies it and renames it to target.
func (d *fetcher) fetchFile(ctx context.Context, f File, target string) error {
	part := target + ".part"
	statePath := part + ".json"
	chunks := int((f.Size + chunkSize - 1) / chunkSize)
	if chunks == 0 {
		chunks = 1
	}
	state := make([]bool, chunks)
	if data, err := os.ReadFile(statePath); err == nil {
		var saved []bool
		if json.Unmarshal(data, &saved) == nil && len(saved) == chunks {
			state = saved
		}
	}
	out, err := os.OpenFile(part, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	if err := out.Truncate(f.Size); err != nil {
		out.Close()
		return diskError(err)
	}
	var pending []int
	for i, ok := range state {
		if ok {
			d.done.Add(chunkLen(f.Size, i))
		} else {
			pending = append(pending, i)
		}
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int, len(pending))
	for _, i := range pending {
		jobs <- i
	}
	close(jobs)
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup
	for w := 0; w < min(connections, len(pending)); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				if err := d.fetchChunk(ctx, f, out, i); err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
					cancel()
					return
				}
				mu.Lock()
				state[i] = true
				data, _ := json.Marshal(state)
				os.WriteFile(statePath, data, 0o644)
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if err := out.Close(); err != nil && firstErr == nil {
		firstErr = diskError(err)
	}
	if firstErr != nil {
		if ctx.Err() != nil && errors.Is(firstErr, context.Canceled) {
			return context.Canceled
		}
		return firstErr
	}
	if err := verifyFile(context.Background(), part, f); err != nil {
		os.Remove(part) // a corrupted chunk cannot be located; start this file over next time
		os.Remove(statePath)
		return err
	}
	os.Remove(statePath)
	return os.Rename(part, target)
}

func chunkLen(size int64, i int) int64 {
	return min(chunkSize, size-int64(i)*chunkSize)
}

// fetchChunk downloads chunk i, retrying transient network failures.
func (d *fetcher) fetchChunk(ctx context.Context, f File, out *os.File, i int) error {
	start := int64(i) * chunkSize
	length := chunkLen(f.Size, i)
	url := d.src.URL + "/" + d.repo + "/resolve/" + d.revision + "/" + f.Path
	var err error
	for attempt := 0; attempt < 6; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(time.Duration(attempt*attempt) * time.Second):
			}
		}
		var written int64
		written, err = d.getRange(ctx, url, out, start, length)
		if err == nil {
			return nil
		}
		d.done.Add(-written) // retry the whole chunk
		var r *retryable
		if ctx.Err() != nil || !errors.As(err, &r) {
			return err
		}
	}
	return fmt.Errorf("下载 %s 失败：%v。请检查网络后重试，已下载的部分会保留。", f.Path, err)
}

func (d *fetcher) getRange(ctx context.Context, url string, out *os.File, start, length int64) (int64, error) {
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if length > 0 {
		req.Header.Set("Range", "bytes="+strconv.FormatInt(start, 10)+"-"+strconv.FormatInt(start+length-1, 10))
	}
	resp, err := d.client.Do(req)
	if err != nil {
		return 0, &retryable{err}
	}
	defer resp.Body.Close()
	if err := statusError(resp, d.src); err != nil {
		return 0, err
	}
	// A server ignoring Range answers 200 with the whole file; that is only
	// usable for the first chunk of a single-chunk file.
	if resp.StatusCode == http.StatusOK && !(start == 0 && resp.ContentLength == length) {
		return 0, fmt.Errorf("%s 不支持分段下载，请切换下载源。", d.src.Name)
	}
	w := &countingWriter{w: io.NewOffsetWriter(out, start), done: &d.done}
	n, err := io.Copy(w, io.LimitReader(resp.Body, length))
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return n, err
		}
		if isDiskFull(err) {
			return n, diskError(err)
		}
		return n, &retryable{err}
	}
	if n != length {
		return n, &retryable{fmt.Errorf("连接中断（收到 %d/%d 字节）", n, length)}
	}
	return n, nil
}

type countingWriter struct {
	w    io.Writer
	done *atomic.Int64
}

func (c *countingWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.done.Add(int64(n))
	return n, err
}

// verifyFile checks a file against its published hash.
func verifyFile(ctx context.Context, name string, f File) error {
	in, err := os.Open(name)
	if err != nil {
		return err
	}
	defer in.Close()
	var h hash.Hash
	want := f.SHA256
	if want != "" {
		h = sha256.New()
	} else {
		// Git blob hash: sha1("blob <size>\x00" + content).
		h = sha1.New()
		fmt.Fprintf(h, "blob %d\x00", f.Size)
		want = f.GitOID
	}
	if _, err := io.Copy(h, &ctxReader{ctx, in}); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); !strings.EqualFold(got, want) {
		return fmt.Errorf("文件 %s 校验失败（下载内容已损坏），请重新下载。", f.Path)
	}
	return nil
}

type ctxReader struct {
	ctx context.Context
	r   io.Reader
}

func (c *ctxReader) Read(p []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, err
	}
	return c.r.Read(p)
}
