package engine

import (
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"translocal/internal/config"
	"translocal/internal/gpu"
	"translocal/internal/models"
)

const gib = 1 << 30

func testConfig(t *testing.T, modelID string, freeGiB, totalGiB float64) Config {
	t.Helper()
	m, _ := models.Lookup(modelID)
	v, _ := m.VariantFor(120)
	return Config{
		Model: m, Variant: v, ModelDir: `D:\models\x`, Host: "127.0.0.1", Port: 18080,
		Device: gpu.Device{UUID: "GPU-test", Name: "RTX 5090", SM: 120,
			TotalBytes: uint64(totalGiB * gib), FreeBytes: uint64(freeGiB * gib)},
	}
}

func TestPlanAutoBudget(t *testing.T) {
	c := testConfig(t, "index-translate-2b", 28, 32)
	p, err := NewPlan(c)
	if err != nil {
		t.Fatal(err)
	}
	if p.BudgetBytes != 8*gib {
		t.Errorf("auto budget = %.2f GiB, want the recommended 8", gpu.GiB(p.BudgetBytes))
	}
	if p.Utilization != 0.25 || p.ContextLen != 8192 || p.MaxSeqs != DefaultMaxSeqs || p.GraphTokens != 512 {
		t.Errorf("unexpected plan %+v", p)
	}
	// Little free memory: the budget shrinks to what is available …
	c.Device.FreeBytes = 7 * gib
	p, err = NewPlan(c)
	if err != nil || gpu.GiB(p.BudgetBytes) > 7-1.27 || gpu.GiB(p.BudgetBytes) < 4 || p.Compact {
		t.Errorf("shrunk budget = %.2f GiB, compact %v, %v", gpu.GiB(p.BudgetBytes), p.Compact, err)
	}
	// … near the minimum with fewer requests at once in smaller steps …
	c.Device.FreeBytes = 5 * gib
	p, err = NewPlan(c)
	if err != nil || !p.Compact || p.MaxSeqs != compactMaxSeqs || p.BatchTokens != compactBatchTokens || p.GraphTokens != 256 {
		t.Errorf("small budget %.2f GiB: %+v, %v", gpu.GiB(p.BudgetBytes), p, err)
	}
	// … but never below the model's minimum.
	c.Device.FreeBytes = 4 * gib
	if _, err = NewPlan(c); err == nil || !strings.Contains(err.Error(), "至少需要 3.5 GB") {
		t.Errorf("want minimum error, got %v", err)
	}
	// A concurrency the user chose is kept on a small budget.
	c.Device.FreeBytes, c.MaxSeqs = 5*gib, 128
	if p, _ = NewPlan(c); p.MaxSeqs != 128 || p.BatchTokens != compactBatchTokens {
		t.Errorf("chosen concurrency: %+v", p)
	}
}

func TestPlanManualBudget(t *testing.T) {
	c := testConfig(t, "index-translate-2b", 20, 32)
	c.VRAMGiB = 12
	p, err := NewPlan(c)
	if err != nil || p.BudgetBytes != 12*gib || p.Utilization != 0.375 {
		t.Fatalf("got %+v, %v", p, err)
	}
	c.VRAMGiB = 3
	if _, err := NewPlan(c); err == nil || !strings.Contains(err.Error(), "低于") {
		t.Errorf("below minimum: %v", err)
	}
	c.VRAMGiB = 19.5
	if _, err := NewPlan(c); err == nil || !strings.Contains(err.Error(), "其他程序占用了 12.0 GB") {
		t.Errorf("above available: %v", err)
	}
}

func TestPlanRejectsWrongVariant(t *testing.T) {
	c := testConfig(t, "hy-mt2-1.8b", 20, 24)
	c.Device.SM = 89 // NVFP4 needs RTX 50
	if _, err := NewPlan(c); err == nil {
		t.Error("NVFP4 on sm 89 must be rejected")
	}
	c.MaxSeqs = 32
	c.Variant, _ = c.Model.VariantFor(89)
	if p, err := NewPlan(c); err != nil || p.GraphTokens != 256 {
		t.Errorf("32 sequences should capture 256-token graphs: %+v %v", p, err)
	}
}

func TestLaunch(t *testing.T) {
	t.Setenv("TRANSLOCAL_VLLM_ARGS", "")
	c := testConfig(t, "index-translate-2b", 28, 32)
	c.APIKey = "sk-secret"
	p, _ := NewPlan(c)
	rt := Runtime{Dir: `C:\T\runtime`, Manifest: RuntimeManifest{Env: map[string]string{"CUDNN_LIB_CONFIG": "GRAPH_JIT_ONLY"}}}
	l := p.Launch(rt, `C:\T\data\cache`)
	args := strings.Join(l.Args, " ")
	for _, want := range []string{
		"from vllm.entrypoints.launchers.api_server.entry import main; main() --model D:\\models\\x",
		"--served-model-name translocal index-translate-2b",
		"--gpu-memory-utilization 0.250",
		"--max-cudagraph-capture-size 512",
		`--override-generation-config {"temperature":0}`,
		"--max-num-batched-tokens 2048",
		"--no-enable-prefix-caching",
		`--default-chat-template-kwargs {"enable_thinking":false}`,
		"--language-model-only",
	} {
		if !strings.Contains(args, want) {
			t.Errorf("missing %q in\n%s", want, args)
		}
	}
	if strings.Contains(args, "sk-secret") {
		t.Error("API key must not appear on the command line")
	}
	env := map[string]string{}
	for _, kv := range l.Env {
		k, v, _ := strings.Cut(kv, "=")
		env[k] = v
	}
	if env["VLLM_API_KEY"] != "sk-secret" || env["CUDA_VISIBLE_DEVICES"] != "GPU-test" || env["CUDNN_LIB_CONFIG"] != "GRAPH_JIT_ONLY" {
		t.Errorf("bad env: %v", env)
	}
	if !strings.HasPrefix(env["PATH"], `C:\T\runtime;`) {
		t.Errorf("PATH must start with the runtime: %s", env["PATH"])
	}

	hy, _ := models.Lookup("hy-mt2-1.8b")
	c.Model, c.Variant = hy, &hy.Variants[0]
	p, _ = NewPlan(c)
	args = strings.Join(p.Launch(rt, "").Args, " ")
	if !strings.Contains(args, `{"repetition_penalty":1.05,"temperature":0.7,"top_k":20,"top_p":0.6}`) ||
		strings.Contains(args, "default-chat-template-kwargs") || !strings.Contains(args, "--linear-backend cutlass") ||
		!strings.Contains(args, "--max-num-batched-tokens 4096 --max-cudagraph-capture-size 1024") || !strings.Contains(args, "--enable-prefix-caching") {
		t.Errorf("Hy-MT2 args: %s", args)
	}

	t.Setenv("TRANSLOCAL_VLLM_ARGS", "--enforce-eager")
	args = strings.Join(p.Launch(rt, "").Args, " ")
	if !strings.Contains(args, `-m vllm.entrypoints.cli.main serve D:\models\x`) || !strings.HasSuffix(args, "--enforce-eager") {
		t.Errorf("debug CLI args: %s", args)
	}
}

func TestEnvironmentDropsHostToolchains(t *testing.T) {
	host := []string{"Path=C:\\Python312;C:\\Windows", "PYTHONPATH=C:\\evil", "CUDA_PATH=C:\\CUDA", "SystemRoot=C:\\Windows",
		"TEMP=C:\\Temp", "HTTPS_PROXY=http://127.0.0.1:10808", "VSINSTALLDIR=C:\\VS", "PATHEXT=.EXE"}
	env := environment(host, Runtime{Dir: `C:\R`}, `C:\cache`, nil)
	joined := strings.Join(env, "\n")
	for _, bad := range []string{"PYTHONPATH", `C:\CUDA`, "VSINSTALLDIR", `C:\Python312`} {
		if strings.Contains(joined, bad) {
			t.Errorf("%s leaked into %s", bad, joined)
		}
	}
	for _, keep := range []string{"TEMP=C:\\Temp", "HTTPS_PROXY=", "PATHEXT=.EXE", "NO_PROXY=127.0.0.1,localhost"} {
		if !strings.Contains(joined, keep) {
			t.Errorf("missing %s", keep)
		}
	}
	paths := 0
	for _, kv := range env {
		if strings.HasPrefix(strings.ToUpper(kv), "PATH=") {
			paths++
		}
	}
	if paths != 1 {
		t.Errorf("want exactly one PATH, got %d", paths)
	}
}

func TestLogParsing(t *testing.T) {
	tokens, conc, ok := kvCapacity("(EngineCore pid=1) INFO 11-14 [kv_cache_utils.py:2328] GPU KV cache size: 1,234,567 tokens, Maximum concurrency for 8,192 tokens per request: 150.70x")
	if !ok || tokens != 1234567 || conc != 150.70 {
		t.Errorf("kvCapacity = %d %f %v", tokens, conc, ok)
	}
	if got := cleanLine("\x1b[32mINFO\x1b[0m  10%\r 50%\r100% done  "); got != "100% done" {
		t.Errorf("cleanLine = %q", got)
	}
	p := &Plan{Config: Config{Port: 18080}, ContextLen: 8192}
	cases := map[string]string{
		"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate": "显存不足",
		"ValueError: To serve at least one request with the models's max seq len (8192), (1.5 GiB KV cache is needed, which is larger than the available KV cache memory (0.5 GiB).": "8192 tokens",
		"OSError: [Errno 10048] error while attempting to bind on address ('127.0.0.1', 18080)":                                                                                      "端口 18080",
		"ValueError: Free memory on device (3.0/8.0 GiB) on startup is less than desired GPU memory utilization (0.9, 7.2 GiB).":                                                     "其他程序",
	}
	for line, want := range cases {
		if got := explainFailure([]string{"noise", line, "Traceback ..."}, p, 1); !strings.Contains(got, want) {
			t.Errorf("explainFailure(%q) = %q, want %q", line, got, want)
		}
	}
	if got := explainFailure([]string{"Traceback (most recent call last):", "torch.AcceleratorError: CUDA error: first", "RuntimeError: second", ""}, p, 3); !strings.Contains(got, "退出码 3") || !strings.Contains(got, "CUDA error: first") {
		t.Errorf("fallback = %q", got)
	}
}

func TestLogBufferWraps(t *testing.T) {
	var b logBuffer
	for i := 0; i < logLines+5; i++ {
		b.add(strconv.Itoa(i))
	}
	got := b.snapshot()
	if len(got) != logLines || got[0] != "5" || got[len(got)-1] != strconv.Itoa(logLines+4) {
		t.Errorf("wrapped buffer: len %d first %s last %s", len(got), got[0], got[len(got)-1])
	}
}

const sampleMetrics = `# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="translocal"} 3.0
vllm:num_requests_waiting{engine="0",model_name="translocal"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="translocal"} 0.25
vllm:generation_tokens_total{engine="0",model_name="translocal"} 1500.0
vllm:prompt_tokens_total{engine="0",model_name="translocal"} 700.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="translocal"} 10.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="translocal"} 2.0
vllm:cache_config_info{block_size="16",num_gpu_blocks="100"} 1.0
`

func TestParseMetrics(t *testing.T) {
	m := parseMetrics(sampleMetrics)
	want := Metrics{Running: 3, Waiting: 1, KVUsage: 0.25, Generated: 1500, Prompt: 700, Requests: 12}
	if m != want {
		t.Errorf("got %+v\nwant %+v", m, want)
	}
	var r tokenRate
	t0 := time.Now()
	r.add(t0, 0)
	if got := r.add(t0.Add(2*time.Second), 1000); got != 500 {
		t.Errorf("rate = %v", got)
	}
}

// The test binary doubles as a fake vLLM server, see TestMain.
func TestMain(m *testing.M) {
	switch os.Getenv("TRANSLOCAL_FAKE_VLLM") {
	case "":
		os.Exit(m.Run())
	case "server":
		fakeServer()
	case "oom":
		fmt.Println("INFO Loading weights took 0.10 seconds")
		fmt.Fprintln(os.Stderr, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
		os.Exit(1)
	case "child":
		time.Sleep(time.Hour)
	case "seqlimit":
		fmt.Println("(EngineCore pid=1) ERROR 11-14 23:01:21 [core.py:1510] ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (196). Each decode sequence requires one Mamba cache block, so CUDA graph capture cannot proceed.")
		fmt.Println("Process EngineCore:")
		time.Sleep(time.Hour)
	case "hang":
		// The engine core dies but the API server waits for it forever, as
		// vLLM does on Windows.
		fmt.Println("(EngineCore pid=1) ERROR 11-14 21:25:48 [core.py:1510] EngineCore failed to start.")
		fmt.Println("Traceback (most recent call last):")
		fmt.Println("torch.AcceleratorError: CUDA error: operation not permitted when stream is capturing")
		fmt.Println("Process EngineCore:")
		time.Sleep(time.Hour)
	}
	os.Exit(0)
}

func fakeServer() {
	port := os.Args[len(os.Args)-1]
	// A grandchild, like vLLM's engine core, that must die with the job.
	child := exec.Command(os.Args[0])
	child.Env = append(os.Environ(), "TRANSLOCAL_FAKE_VLLM=child")
	child.Start()
	os.WriteFile(os.Getenv("TRANSLOCAL_FAKE_CHILD_PID"), []byte(strconv.Itoa(child.Process.Pid)), 0o644)
	fmt.Println("\x1b[32mINFO\x1b[0m Loading weights took 0.10 seconds")
	fmt.Println("INFO GPU KV cache size: 123,456 tokens, Maximum concurrency for 8,192 tokens per request: 15.07x")
	fmt.Println("INFO key sk-secret must be redacted")
	http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {})
	http.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, sampleMetrics) })
	http.ListenAndServe("127.0.0.1:"+port, nil)
}

func freePort(t *testing.T) int {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}

func fakeLaunch(t *testing.T, mode string, port int) (Plan, Launch, string) {
	pidFile := filepath.Join(t.TempDir(), "child.pid")
	p := Plan{Config: Config{Host: "127.0.0.1", Port: port, APIKey: "sk-secret"}, ContextLen: 8192}
	return p, Launch{
		Exe:  os.Args[0],
		Args: []string{"--port", strconv.Itoa(port)},
		Env:  append(os.Environ(), "TRANSLOCAL_FAKE_VLLM="+mode, "TRANSLOCAL_FAKE_CHILD_PID="+pidFile),
	}, pidFile
}

func waitFor(t *testing.T, s *Supervisor, what string, cond func(Status) bool) Status {
	t.Helper()
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if st := s.Status(); cond(st) {
			return st
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s; status %+v; logs %v", what, s.Status(), s.Logs())
	return Status{}
}

func processAlive(pid int) bool {
	h, err := syscall.OpenProcess(0x1000 /* PROCESS_QUERY_LIMITED_INFORMATION */, false, uint32(pid))
	if err != nil {
		return false
	}
	defer syscall.CloseHandle(h)
	var code uint32
	return syscall.GetExitCodeProcess(h, &code) == nil && code == 259 // STILL_ACTIVE
}

func TestSupervisorLifecycle(t *testing.T) {
	logs := t.TempDir()
	s := NewSupervisor(logs, nil)
	port := freePort(t)
	p, l, pidFile := fakeLaunch(t, "server", port)
	if err := s.Start(p, l); err != nil {
		t.Fatal(err)
	}
	if err := s.Start(p, l); err == nil {
		t.Error("second Start must fail while running")
	}
	st := waitFor(t, s, "ready", func(st Status) bool { return st.State == Ready && st.Metrics.Running == 3 })
	if st.KVTokens != 123456 || st.MaxConcurrency != 15.07 || st.Metrics.Generated != 1500 {
		t.Errorf("status %+v", st)
	}
	data, _ := os.ReadFile(pidFile)
	child, _ := strconv.Atoi(string(data))
	if !processAlive(child) {
		t.Fatal("fake engine child is not running")
	}
	s.Stop()
	if st := s.Status(); st.State != Stopped {
		t.Errorf("after Stop: %+v", st)
	}
	time.Sleep(200 * time.Millisecond)
	if processAlive(child) {
		t.Error("grandchild survived Stop; the job object did not kill the tree")
	}
	if entries, _ := os.ReadDir(logs); len(entries) != 0 {
		t.Errorf("log files written although saving is off: %v", entries)
	}
	if lines := s.Logs(); !slices.Contains(lines, "INFO Loading weights took 0.10 seconds") {
		t.Errorf("colour codes not stripped: %q", lines)
	}
	// The port is free again, so the service can restart at once.
	s.SaveLogs(true)
	if err := s.Start(p, l); err != nil {
		t.Fatal(err)
	}
	waitFor(t, s, "ready again", func(st Status) bool { return st.State == Ready })
	s.Stop()
	logText, _ := os.ReadFile(filepath.Join(logs, "vllm.log"))
	if strings.Contains(string(logText), "sk-secret") || !strings.Contains(string(logText), "key *** must") {
		t.Errorf("API key not redacted in log file:\n%s", logText)
	}
}

func TestSupervisorExplainsCrash(t *testing.T) {
	s := NewSupervisor(t.TempDir(), nil)
	p, l, _ := fakeLaunch(t, "oom", freePort(t))
	if err := s.Start(p, l); err != nil {
		t.Fatal(err)
	}
	st := waitFor(t, s, "failure", func(st Status) bool { return st.State == Failed })
	if !strings.Contains(st.Error, "显存不足") {
		t.Errorf("error = %q", st.Error)
	}
}

func TestSupervisorEndsHungServer(t *testing.T) {
	s := NewSupervisor(t.TempDir(), nil)
	p, l, _ := fakeLaunch(t, "hang", freePort(t))
	if err := s.Start(p, l); err != nil {
		t.Fatal(err)
	}
	st := waitFor(t, s, "failure", func(st Status) bool { return st.State == Failed })
	if !strings.Contains(st.Error, "operation not permitted when stream is capturing") {
		t.Errorf("error = %q", st.Error)
	}
}

func TestSupervisorPortInUse(t *testing.T) {
	ln, _ := net.Listen("tcp", "127.0.0.1:0")
	defer ln.Close()
	port := ln.Addr().(*net.TCPAddr).Port
	p, l, _ := fakeLaunch(t, "server", port)
	if err := NewSupervisor(t.TempDir(), nil).Start(p, l); err == nil || !strings.Contains(err.Error(), strconv.Itoa(port)) {
		t.Errorf("want port error, got %v", err)
	}
}

func TestLaunchLowLatency(t *testing.T) {
	rt := Runtime{Dir: `C:\T\runtime`}
	c := testConfig(t, "index-translate-2b", 28, 32)
	p, _ := NewPlan(c)
	if strings.Contains(strings.Join(p.Launch(rt, "").Args, " "), "--speculative-config") {
		t.Error("speculative decoding must be off by default")
	}
	c.LowLatency = true
	p, _ = NewPlan(c)
	if !strings.Contains(strings.Join(p.Launch(rt, "").Args, " "), `--speculative-config {"method":"mtp","num_speculative_tokens":2}`) {
		t.Error("low latency mode must enable MTP for Index-Translate")
	}
	hy, _ := models.Lookup("hy-mt2-1.8b")
	c.Model, c.Variant = hy, &hy.Variants[0]
	p, _ = NewPlan(c)
	if strings.Contains(strings.Join(p.Launch(rt, "").Args, " "), "--speculative-config") {
		t.Error("Hy-MT2 has no MTP head")
	}
}

func TestStartupModes(t *testing.T) {
	t.Setenv("TRANSLOCAL_VLLM_ARGS", "")
	rt := Runtime{Manifest: RuntimeManifest{ParallelStart: true}}
	for _, tc := range []struct {
		model, variant          string
		mode                    int
		mtp, sparse, uncompiled bool
	}{
		{"hy-mt3-1.8b", "nvfp4", config.StartupAuto, false, true, true},
		{"hy-mt3-1.8b", "nvfp4", config.StartupThroughput, false, false, false},
		{"hy-mt3-1.8b", "int4", config.StartupAuto, false, true, true},
		{"hy-mt3-1.8b", "int4", config.StartupThroughput, false, false, false},
		{"hy-mt2-1.8b", "nvfp4", config.StartupAuto, false, true, true},
		{"hy-mt2-1.8b", "nvfp4", config.StartupThroughput, false, false, false},
		{"hy-mt2-1.8b", "int4", config.StartupAuto, false, true, true},
		{"hy-mt2-1.8b", "int4", config.StartupThroughput, false, false, false},
		{"index-translate-2b", "fp4", config.StartupAuto, false, true, false},
		{"index-translate-2b", "fp4", config.StartupThroughput, false, false, false},
		{"index-translate-2b", "fp8", config.StartupAuto, false, true, false},
		{"index-translate-2b", "fp8", config.StartupThroughput, false, false, false},
		{"index-translate-2b", "fp4", config.StartupAuto, true, true, false},
		{"index-translate-2b", "fp4", config.StartupThroughput, true, false, false},
		{"index-translate-2b", "fp8", config.StartupAuto, true, true, false},
		{"index-translate-2b", "fp8", config.StartupThroughput, true, false, false},
	} {
		c := testConfig(t, tc.model, 28, 32)
		v, ok := c.Model.Variant(tc.variant)
		if !ok {
			t.Fatalf("missing variant %s/%s", tc.model, tc.variant)
		}
		c.Variant = v
		c.LowLatency, c.StartupMode = tc.mtp, tc.mode
		p, err := NewPlan(c)
		if err != nil {
			t.Fatal(err)
		}
		l := p.Launch(rt, "")
		if !slices.Contains(l.Args, "from translocal_vllm.parallel_start import serve; serve()") ||
			slices.Contains(l.Args, "--cudagraph-capture-sizes") != tc.sparse ||
			slices.Contains(l.Args, "--compilation-config") != tc.uncompiled {
			t.Errorf("incorrect startup settings for %+v: %v", tc, l.Args)
		}
	}
	for _, n := range []int{1, 32, 196, 256, 512, 1024} {
		limit := graphTokens(n, 2048)
		sizes := captureSizes(limit, n)
		if sizes[0] != 1 || sizes[len(sizes)-1] != limit || !slices.IsSorted(sizes) ||
			len(slices.Compact(slices.Clone(sizes))) != len(sizes) || (n <= limit && !slices.Contains(sizes, n)) {
			t.Errorf("incorrect capture sizes for concurrency %d: %v", n, sizes)
		}
	}
}

func TestSeqLimit(t *testing.T) {
	lines := []string{"noise", "(EngineCore pid=1) ERROR ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (196). Each decode sequence requires one Mamba cache block, so CUDA graph capture cannot proceed."}
	if n := SeqLimit(lines); n != 196 {
		t.Errorf("SeqLimit = %d", n)
	}
	p := &Plan{Config: Config{Port: 18080}, MaxSeqs: 256}
	if got := explainFailure(lines, p, 1); !strings.Contains(got, "只够同时处理 196 个请求") {
		t.Errorf("explanation = %q", got)
	}
	q := Plan{MaxSeqs: 256, BatchTokens: 2048, GraphTokens: 512}.WithMaxSeqs(64)
	if q.MaxSeqs != 64 || q.GraphTokens != 256 || q.Config.MaxSeqs != 0 {
		t.Errorf("WithMaxSeqs = %+v", q)
	}
}

func TestSupervisorRetries(t *testing.T) {
	s := NewSupervisor(t.TempDir(), nil)
	port := freePort(t)
	p, l, _ := fakeLaunch(t, "seqlimit", port)
	p.MaxSeqs = 256
	_, good, _ := fakeLaunch(t, "server", port)
	var sawFailed bool
	s.onChange = func() {
		if s.Status().State == Failed {
			sawFailed = true
		}
	}
	s.SetRetry(func(failed Plan, logs []string) (Plan, Launch, string, bool) {
		if n := SeqLimit(logs); n != 196 {
			t.Errorf("SeqLimit = %d", n)
		}
		return failed.WithMaxSeqs(192), good, "retrying", true
	})
	if err := s.Start(p, l); err != nil {
		t.Fatal(err)
	}
	st := waitFor(t, s, "ready after retry", func(st Status) bool { return st.State == Ready })
	if st.Plan.MaxSeqs != 192 || sawFailed {
		t.Errorf("plan %d, saw failure %v", st.Plan.MaxSeqs, sawFailed)
	}
	s.Stop()
}

func TestFits(t *testing.T) {
	m, _ := models.Lookup("hy-mt2-1.8b")
	v := &m.Variants[1]
	if Fits(v, gpu.Device{TotalBytes: uint64(v.MinVRAMGiB*gib) + gib/2}) {
		t.Error("a card without room for the reserve must not fit")
	}
	if !Fits(v, gpu.Device{TotalBytes: 8 * gib}) {
		t.Error("an 8 GB card must fit Hy-MT2")
	}
}

func TestMaxLenLimit(t *testing.T) {
	lines := []string{"ValueError: To serve at least one request with the model's max seq len (8192), (1.00 GiB KV cache is needed, which is larger than the available KV cache memory (0.50 GiB). Based on the available memory, the estimated maximum model length is 4321. Try increasing"}
	if n := MaxLenLimit(lines); n != 4321 {
		t.Errorf("MaxLenLimit = %d", n)
	}
	if n := MaxLenLimit([]string{"nothing"}); n != 0 {
		t.Errorf("MaxLenLimit without a match = %d", n)
	}
}

func TestNoKVRoomExplained(t *testing.T) {
	lines := []string{"ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization`"}
	if !NoKVRoom(lines) || NoKVRoom([]string{"fine"}) {
		t.Error("NoKVRoom")
	}
	if got := explainFailure(lines, &Plan{ContextLen: 8192}, 1); !strings.Contains(got, "没有剩余显存给 KV 缓存") {
		t.Errorf("explanation = %q", got)
	}
}
