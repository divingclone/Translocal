package app

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"translocal/internal/config"
	"translocal/internal/download"
	"translocal/internal/engine"
	"translocal/internal/gpu"
	"translocal/internal/models"
)

func newTestApp(t *testing.T) *App {
	t.Setenv("TRANSLOCAL_HOME", t.TempDir())
	paths, err := config.Locate()
	if err != nil {
		t.Fatal(err)
	}
	a := New(paths, nil)
	t.Cleanup(a.Close)
	if _, err := a.GPU(); errors.Is(err, gpu.ErrNoDriver) {
		t.Skip("needs an NVIDIA GPU")
	}
	return a
}

// fakeInstall writes a marker and empty files so download.Check passes.
func fakeInstall(t *testing.T, a *App, id string) {
	m, _ := models.Lookup(id)
	v, ok := a.variant(m)
	if !ok {
		t.Fatalf("no variant of %s for this GPU", id)
	}
	dir := filepath.Join(a.modelsDir(), m.DirName(v))
	os.MkdirAll(dir, 0o755)
	os.WriteFile(filepath.Join(dir, "config.json"), []byte("{}"), 0o644)
	marker, _ := json.Marshal(download.Marker{Repo: v.Repo, Revision: v.Revision,
		Files: []download.File{{Path: "config.json", Size: 2}}})
	os.WriteFile(filepath.Join(dir, "translocal.json"), marker, 0o644)
}

func TestFreshInstall(t *testing.T) {
	a := newTestApp(t)
	if !errors.Is(a.RuntimeError(), engine.ErrNoRuntime) {
		t.Errorf("runtime error = %v", a.RuntimeError())
	}
	if err := a.StartService(); err == nil {
		t.Error("starting without a runtime must fail")
	}
	list := a.Models()
	if len(list) != len(models.All()) {
		t.Fatalf("listed %d models", len(list))
	}
	for _, st := range list {
		if st.Variant == nil || st.Installed || st.Active {
			t.Errorf("%s: %+v", st.Model.ID, st)
		}
	}
}

func TestActiveModelAndSettings(t *testing.T) {
	a := newTestApp(t)
	fakeInstall(t, a, "index-translate-2b")
	m, _, ok := a.activeModel()
	if !ok || m.ID != "index-translate-2b" {
		t.Fatalf("active = %v %v", m, ok)
	}
	fakeInstall(t, a, "hy-mt2-1.8b")
	if m, _, _ := a.activeModel(); m.ID != "hy-mt2-1.8b" {
		t.Errorf("without a choice the first installed model is used, got %s", m.ID)
	}
	if err := a.SetActiveModel("index-translate-2b"); err != nil {
		t.Fatal(err)
	}
	if m, _, _ := a.activeModel(); m.ID != "index-translate-2b" {
		t.Errorf("chosen model ignored, got %s", m.ID)
	}
	saved, err := config.Load(a.Paths.SettingsFile())
	if err != nil || saved.Model != "index-translate-2b" {
		t.Errorf("settings not saved: %+v %v", saved, err)
	}
	if err := a.DeleteModel("index-translate-2b"); err != nil {
		t.Fatal(err)
	}
	if m, _, _ := a.activeModel(); m.ID != "hy-mt2-1.8b" {
		t.Errorf("after deleting the chosen model, fall back to another; got %s", m.ID)
	}
	if a.NeedsRestart() {
		t.Error("a stopped service never needs a restart")
	}
}

func TestRetryWithinBudget(t *testing.T) {
	a := newTestApp(t)
	m, _ := models.Lookup("index-translate-2b")
	p := engine.Plan{Config: engine.Config{Model: m, Variant: &m.Variants[0]}, ContextLen: 8192, MaxSeqs: 256, BatchTokens: 2048}
	tooLong := []string{"ValueError: To serve at least one request with the model's max seq len (8192), (1.2 GiB KV cache is needed, which is larger than the available KV cache memory (0.6 GiB). Based on the available memory, the estimated maximum model length is 4700. Try increasing"}
	q, _, stage, ok := a.retryWithinBudget(p, tooLong)
	if !ok || q.ContextLen != 4096 || q.MaxSeqs != 256 || !strings.Contains(stage, "4096") {
		t.Fatalf("length retry: %v ctx %d seqs %d %q", ok, q.ContextLen, q.MaxSeqs, stage)
	}
	tooMany := []string{"ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (100). Each decode sequence"}
	r, _, _, ok := a.retryWithinBudget(q, tooMany)
	if !ok || r.ContextLen != 4096 || r.MaxSeqs != 96 {
		t.Fatalf("concurrency retry: %v ctx %d seqs %d", ok, r.ContextLen, r.MaxSeqs)
	}
	if got := a.limits[limitKey(p)].apply(p); got.ContextLen != 4096 || got.MaxSeqs != 96 {
		t.Errorf("later starts should use both limits, got ctx %d seqs %d", got.ContextLen, got.MaxSeqs)
	}
	// A length the user chose is kept: the failure is reported instead.
	p.Config.ContextLen = 8192
	if _, _, _, ok := a.retryWithinBudget(p, tooLong); ok {
		t.Error("a length set by the user must not be lowered")
	}
	if _, _, _, ok := a.retryWithinBudget(q, []string{"ValueError: ... estimated maximum model length is 1500."}); ok {
		t.Error("lengths under 2048 are not worth starting")
	}
}

func TestRetryCompactsWhenNoKVRoom(t *testing.T) {
	a := newTestApp(t)
	m, _ := models.Lookup("hy-mt2-1.8b")
	p := engine.Plan{Config: engine.Config{Model: m, Variant: &m.Variants[0]}, ContextLen: 8192, MaxSeqs: 256, BatchTokens: 4096, GraphTokens: 1024}
	noRoom := []string{"(EngineCore pid=1) ERROR ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine."}
	q, _, _, ok := a.retryWithinBudget(p, noRoom)
	if !ok || !q.Compact || q.MaxSeqs != 64 || q.BatchTokens != 2048 {
		t.Fatalf("compact retry: %v %+v", ok, q)
	}
	// Already compact: report the failure instead of retrying forever.
	if _, _, _, ok := a.retryWithinBudget(q, noRoom); ok {
		t.Error("a compact plan without room must fail")
	}
}

func TestRetryAfterFreshCompile(t *testing.T) {
	a := newTestApp(t)
	m, _ := models.Lookup("index-translate-2b")
	p := engine.Plan{Config: engine.Config{Model: m, Variant: &m.Variants[0]}, ContextLen: 8192, MaxSeqs: 256, BatchTokens: 2048}.Compacted()
	cold := []string{"INFO [backends.py:398] [backbone] Compiling a graph for compile range (1, 2048) takes 95.1 s",
		"ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization`"}
	q, _, stage, ok := a.retryWithinBudget(p, cold)
	if !ok || q.MaxSeqs != p.MaxSeqs || !strings.Contains(stage, "编译缓存") {
		t.Fatalf("rerun after compiling: %v %q", ok, stage)
	}
	if _, _, _, ok := a.retryWithinBudget(q, cold); ok {
		t.Error("only one rerun")
	}
	warm := []string{"Directly load the compiled graph(s) for compile range (1, 2048) from the cache", cold[1]}
	b := newTestApp(t)
	if _, _, _, ok := b.retryWithinBudget(p, warm); ok {
		t.Error("a start that loaded its compiled model has no reason to run again")
	}
}
