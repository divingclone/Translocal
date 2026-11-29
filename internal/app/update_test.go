package app

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"translocal/internal/config"
)

func TestCompareVersions(t *testing.T) {
	cases := []struct {
		a, b string
		want int
	}{
		{"0.2.0", "0.1.0", 1},
		{"v0.10.0", "v0.2.0", 1},
		{"1.0.0", "0.9.9", 1},
		{"0.1.0", "0.1.0", 0},
		{"v0.1.0", "0.1", 0},
		{"0.1.0", "0.2.0", -1},
		{"0.2.0", "0.2.0-rc1", 1},
		{"0.2.0-rc1", "0.2.0", -1},
		{"invalid", "0.1.0", 0},
	}
	for _, tc := range cases {
		if got := compareVersions(tc.a, tc.b); got != tc.want {
			t.Errorf("compareVersions(%q, %q) = %d, want %d", tc.a, tc.b, got, tc.want)
		}
	}
}

func TestSafeReleaseURL(t *testing.T) {
	good := "https://github.com/divingclone/Translocal/releases/tag/v0.2.0"
	if got := safeReleaseURL(good); got != good {
		t.Errorf("safeReleaseURL(%q) = %q", good, got)
	}
	for _, bad := range []string{"", "http://github.com/x", "https://evil.example/x", "javascript:alert(1)"} {
		if got := safeReleaseURL(bad); got != ReleasesURL {
			t.Errorf("safeReleaseURL(%q) = %q, want fallback %q", bad, got, ReleasesURL)
		}
	}
}

func newUpdateTestApp(t *testing.T, handler http.HandlerFunc) (*App, chan struct{}) {
	t.Helper()
	t.Setenv("TRANSLOCAL_HOME", t.TempDir())
	paths, err := config.Locate()
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	done := make(chan struct{}, 8)
	a := New(paths, func() {
		select {
		case done <- struct{}{}:
		default:
		}
	})
	t.Cleanup(a.Close)
	a.mu.Lock()
	a.updateAPIURL = srv.URL
	a.download = srv.Client()
	a.mu.Unlock()
	return a, done
}

func waitUpdateDone(t *testing.T, a *App, ch chan struct{}) UpdateStatus {
	t.Helper()
	deadline := time.After(3 * time.Second)
	for {
		st := a.UpdateStatus()
		if !st.Checking && (st.Checked || st.Error != "") {
			return st
		}
		select {
		case <-ch:
		case <-deadline:
			t.Fatalf("timed out waiting for update check; status=%+v", a.UpdateStatus())
		}
	}
}

func TestCheckUpdateFindsNewerRelease(t *testing.T) {
	a, ch := newUpdateTestApp(t, func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"tag_name":"v0.2.0","html_url":"https://github.com/divingclone/Translocal/releases/tag/v0.2.0"}`)
	})
	a.CheckUpdate("0.1.0", false)
	st := waitUpdateDone(t, a, ch)
	if !st.Available || st.Latest.Version != "0.2.0" || st.Error != "" {
		t.Fatalf("unexpected status: %+v", st)
	}
	info, ok := a.TakeUpdateNotice()
	if !ok || info.Version != "0.2.0" {
		t.Fatalf("TakeUpdateNotice = %+v, %v", info, ok)
	}
	if _, ok := a.TakeUpdateNotice(); ok {
		t.Fatal("TakeUpdateNotice must only fire once for the same release")
	}
}

func TestCheckUpdateUpToDate(t *testing.T) {
	a, ch := newUpdateTestApp(t, func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"tag_name":"v0.1.0","html_url":"https://github.com/divingclone/Translocal/releases/tag/v0.1.0"}`)
	})
	a.CheckUpdate("0.1.0", true)
	st := waitUpdateDone(t, a, ch)
	if st.Available || !st.Checked || st.Error != "" {
		t.Fatalf("unexpected status: %+v", st)
	}
	if _, ok := a.TakeUpdateNotice(); ok {
		t.Fatal("up-to-date must not produce a notice")
	}
}

func TestCheckUpdateErrorVisibility(t *testing.T) {
	a, ch := newUpdateTestApp(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	})
	// Automatic startup check fails silently.
	a.CheckUpdate("0.1.0", false)
	deadline := time.After(3 * time.Second)
	for a.UpdateStatus().Checking {
		select {
		case <-ch:
		case <-deadline:
			t.Fatal("timed out waiting for silent check")
		}
	}
	if st := a.UpdateStatus(); st.Error != "" || st.Available {
		t.Fatalf("startup check must fail silently: %+v", st)
	}

	// Manual check reports a user-facing error.
	a.CheckUpdate("0.1.0", true)
	st := waitUpdateDone(t, a, ch)
	if st.Error == "" {
		t.Fatalf("manual check should report error on 404: %+v", st)
	}
}
