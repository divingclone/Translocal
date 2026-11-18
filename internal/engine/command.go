package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"translocal/internal/config"
	"translocal/internal/models"
)

// ServedName is the model name every API client can use, whatever model is
// loaded, so client configuration survives switching models.
const ServedName = "translocal"

// Runtime is the bundled Python + vLLM folder.
type Runtime struct {
	Dir      string
	Manifest RuntimeManifest
}

// RuntimeManifest is runtime/translocal-runtime.json, written by the
// runtime build. Env carries settings that depend on how the runtime was
// built, e.g. which optional libraries were removed.
type RuntimeManifest struct {
	ParallelStart bool              `json:"parallelStart"`
	Python        string            `json:"python"`
	Torch         string            `json:"torch"`
	VLLM          string            `json:"vllm"`
	Env           map[string]string `json:"env"`
}

const manifestName = "translocal-runtime.json"

// ErrNoRuntime means the runtime folder is missing or incomplete.
var ErrNoRuntime = errors.New("运行环境缺失或不完整。请重新解压完整的 Translocal 程序包，不要只复制 Translocal.exe。")

// OpenRuntime checks the runtime folder and reads its manifest.
func OpenRuntime(dir string) (Runtime, error) {
	rt := Runtime{Dir: dir}
	data, err := os.ReadFile(filepath.Join(dir, manifestName))
	if err != nil {
		return rt, ErrNoRuntime
	}
	if err := json.Unmarshal(data, &rt.Manifest); err != nil {
		return rt, fmt.Errorf("运行环境清单已损坏：%w", err)
	}
	if _, err := os.Stat(rt.Python()); err != nil {
		return rt, ErrNoRuntime
	}
	return rt, nil
}

// Python is the runtime's interpreter.
func (rt Runtime) Python() string { return filepath.Join(rt.Dir, "python.exe") }

func (rt Runtime) sitePackages() string { return filepath.Join(rt.Dir, "Lib", "site-packages") }

// Launch is a fully specified process to start.
type Launch struct {
	Exe  string
	Args []string
	Env  []string
	Dir  string
}

// Launch builds the vLLM server command for p.
func (p Plan) Launch(rt Runtime, cacheDir string) Launch {
	// The single HTTP server has a dedicated entry point. The general CLI
	// imports and constructs parsers for every subcommand, including bench.
	// -c also avoids importing the API launcher again in Windows spawn.
	extraArgs := strings.Fields(os.Getenv("TRANSLOCAL_VLLM_ARGS"))
	args := []string{"-s", "-X", "utf8"}
	if len(extraArgs) == 0 {
		entry := "from vllm.entrypoints.launchers.api_server.entry import main; main()"
		if rt.Manifest.ParallelStart {
			entry = "from translocal_vllm.parallel_start import serve; serve()"
		}
		args = append(args, "-c", entry, "--model", p.ModelDir)
	} else {
		// Debug options can select other serve modes handled by the CLI.
		args = append(args, "-m", "vllm.entrypoints.cli.main", "serve", p.ModelDir)
	}
	args = append(args,
		"--host", p.Host,
		"--port", strconv.Itoa(p.Port),
		"--served-model-name", ServedName, p.Model.ID,
		"--max-model-len", strconv.Itoa(p.ContextLen),
		"--max-num-seqs", strconv.Itoa(p.MaxSeqs),
		"--max-num-batched-tokens", strconv.Itoa(p.BatchTokens),
		"--max-cudagraph-capture-size", strconv.Itoa(p.GraphTokens),
		"--gpu-memory-utilization", strconv.FormatFloat(p.Utilization, 'f', 3, 64),
		prefixCachingFlag(p.Model.PrefixCaching),
		// Ignore checkpoint sampling defaults (often tuned for chat) in favour
		// of the translation defaults declared in the registry.
		"--generation-config", "vllm",
		"--override-generation-config", samplingJSON(p.Model.Family.Sampling),
		"--disable-uvicorn-access-log",
	)
	if p.LowLatency && p.Model.MTP != "" {
		args = append(args, "--speculative-config", p.Model.MTP)
	}
	if kw := p.Model.Family.ChatTemplateKwargs; len(kw) > 0 {
		data, _ := json.Marshal(kw)
		args = append(args, "--default-chat-template-kwargs", string(data))
	}
	args = append(args, p.Model.Args...)
	args = append(args, p.Variant.Args...)
	if p.Variant.SparseGraphs && p.StartupMode != config.StartupThroughput && !(p.LowLatency && p.Model.MTP != "") && len(extraArgs) == 0 {
		args = append(args, p.Variant.AutoArgs...)
		args = append(args, "--cudagraph-capture-sizes")
		for _, size := range captureSizes(p.GraphTokens, p.MaxSeqs) {
			args = append(args, strconv.Itoa(size))
		}
	}
	// For benchmarks and debugging only: extra space-separated arguments.
	args = append(args, extraArgs...)

	env := map[string]string{}
	for k, v := range rt.Manifest.Env {
		env[k] = v
	}
	for k, v := range p.Variant.Env {
		env[k] = v
	}
	if p.APIKey != "" {
		// Passed by environment rather than argument so it never appears in
		// process listings or logged command lines.
		env["VLLM_API_KEY"] = p.APIKey
	}
	env["CUDA_VISIBLE_DEVICES"] = p.Device.UUID
	return Launch{
		Exe:  rt.Python(),
		Args: args,
		Env:  environment(os.Environ(), rt, cacheDir, env),
		Dir:  rt.Dir,
	}
}

// Capture every small decode batch used by the standard schedule, then widen
// the intervals as the batch grows. Keep the configured concurrency and the
// largest mixed batch exact, including after an automatic memory retry.
func captureSizes(limit, maxSeqs int) []int {
	sizes := []int{}
	for _, size := range []int{1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896} {
		if size < limit && size != maxSeqs {
			sizes = append(sizes, size)
		}
	}
	if maxSeqs > 0 && maxSeqs < limit {
		sizes = append(sizes, maxSeqs)
	}
	sizes = append(sizes, limit)
	sort.Ints(sizes)
	return sizes
}

func samplingJSON(s models.Sampling) string {
	m := map[string]any{"temperature": s.Temperature}
	if s.TopP > 0 {
		m["top_p"] = s.TopP
	}
	if s.TopK > 0 {
		m["top_k"] = s.TopK
	}
	if s.RepetitionPenalty > 0 {
		m["repetition_penalty"] = s.RepetitionPenalty
	}
	data, _ := json.Marshal(m)
	return string(data)
}

// hostPrefixes are environment variables of host toolchains and Python
// installations that must not leak into the bundled runtime: a stray
// PYTHONPATH or CUDA_PATH breaks imports or makes Triton use another
// compiler.
var hostPrefixes = []string{"PYTHON", "VIRTUAL_ENV", "CONDA", "CUDA", "NVCC", "CUDNN", "TORCH", "VLLM",
	"TRITON", "FLASHINFER", "HF_", "HUGGINGFACE", "TRANSFORMERS", "TOKENIZERS", "VS", "VC", "WINDOWSSDK",
	"UCRT", "UNIVERSALCRT", "INCLUDE", "LIB", "CMAKE", "CC", "CXX"}

// environment builds the vLLM process environment from the host's, keeping
// only neutral variables (SystemRoot, TEMP, proxies, …) and pinning
// everything the runtime depends on to files inside the runtime folder.
func environment(host []string, rt Runtime, cacheDir string, extra map[string]string) []string {
	env := map[string]string{}
	for _, kv := range host {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || k == "" {
			continue
		}
		upper := strings.ToUpper(k)
		drop := upper == "PATH" // replaced below; Windows spells it "Path"
		for _, p := range hostPrefixes {
			if strings.HasPrefix(upper, p) {
				drop = true
				break
			}
		}
		if !drop {
			env[k] = v
		}
	}
	system := env["SystemRoot"]
	if system == "" {
		system = `C:\Windows`
	}
	sp := rt.sitePackages()
	nvidia := filepath.Join(sp, "triton", "backends", "nvidia")
	env["PATH"] = strings.Join([]string{
		rt.Dir, filepath.Join(rt.Dir, "Scripts"), filepath.Join(sp, "torch", "lib"),
		filepath.Join(system, "System32"), system,
	}, ";")
	for k, v := range map[string]string{
		"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1",
		"VLLM_HOST_IP": "127.0.0.1", "TOKENIZERS_PARALLELISM": "false", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
		// Triton compiles its launchers with the TinyCC and PTXAS it ships.
		// The C++ compiler points at a file that does not exist so nothing
		// ever picks up a Visual Studio installation on the user's machine.
		"CC":        filepath.Join(sp, "triton", "runtime", "tcc", "tcc.exe"),
		"CXX":       filepath.Join(rt.Dir, "no-host-cpp-compiler.exe"),
		"CUDA_PATH": nvidia, "CUDA_HOME": nvidia,
		"FLASHINFER_DISABLE_JIT": "1",
		"VLLM_NO_USAGE_STATS":    "1", "VLLM_DO_NOT_TRACK": "1", "DO_NOT_TRACK": "1",
		"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
		// Compile caches nest deeply, and Windows limits paths to 260
		// characters unless long paths are enabled machine-wide. vLLM's AOT
		// cache adds a 64-character hash per level; the regular compile
		// cache uses 10 and still skips recompiling on later starts. The
		// folder names are kept to one letter for the same reason.
		"VLLM_USE_AOT_COMPILE":      "0",
		"VLLM_CACHE_ROOT":           filepath.Join(cacheDir, "v"),
		"TRITON_CACHE_DIR":          filepath.Join(cacheDir, "t"),
		"TORCHINDUCTOR_CACHE_DIR":   filepath.Join(cacheDir, "i"),
		"FLASHINFER_WORKSPACE_BASE": filepath.Join(cacheDir, "f"),
		"CUDA_CACHE_PATH":           filepath.Join(cacheDir, "c"),
		"HF_HOME":                   filepath.Join(cacheDir, "h"),
		// Local requests must never go through a system or user proxy.
		"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
	} {
		env[k] = v
	}
	for k, v := range extra {
		env[k] = v
	}
	out := make([]string, 0, len(env))
	for k, v := range env {
		out = append(out, k+"="+v)
	}
	sort.Strings(out)
	return out
}

// prefixCachingFlag is set explicitly either way: vLLM enables prefix
// caching by default, which for hybrid models changes how state is cached.
func prefixCachingFlag(on bool) string {
	if on {
		return "--enable-prefix-caching"
	}
	return "--no-enable-prefix-caching"
}
