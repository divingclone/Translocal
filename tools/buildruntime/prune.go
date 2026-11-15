package main

import (
	"path"
	"slices"
	"strings"
)

// The bundled runtime only serves text translation models. These rules drop
// files that inference never loads, to keep the portable ZIP small. Every
// rule must keep the smoke test and real model starts passing; when in
// doubt, keep the file.

// optionalPackages are site-packages entries (and their .dist-info) for
// audio, video, image and debugging features.
var optionalPackages = []string{"torchaudio", "torchcodec", "pynvvideocodec", "cv2", "opencv_python_headless",
	"numba", "llvmlite", "z3", "z3_solver", "tilelang",
	// CuTe DSL kernels, used by vLLM only for DeepSeek and B200-class GPUs.
	"nvidia_cutlass_dsl", "nvidia_cutlass_dsl_libs_base", "nvidia_cutlass_dsl_libs_core",
	"nvidia_cutlass_dsl_libs_cu12", "nvidia_cutlass_dsl_libs_cu13", "nvidia_cutlass_dsl_packages.pth",
	"quack", "quack_kernels",
	// cuDNN's Python frontend (FlashInfer's cuDNN attention) and xformers
	// (unused by vLLM on Windows). torchvision and CUDA Python stay: vLLM's
	// Qwen3.5 module and the humming kernels import them when loaded.
	"cudnn", "nvidia_cudnn_frontend", "xformers",
	// The runtime never installs packages; uv installs them at build time.
	"pip"}

// stubbedLibraries are CUDA libraries torch_cuda.dll links to but text
// inference never calls; build replaces each with a stub DLL (stubdll.go)
// exporting what the remaining binaries import from it. Together they took
// 440 MiB of the ZIP.
var stubbedLibraries = []string{"torch/lib/cufft64_12.dll", "torch/lib/cusparse64_12.dll", "torch/lib/cusolver64_12.dll"}

// testedPackages ship their own test suites inside the package.
var testedPackages = []string{"numpy", "sympy", "networkx", "mpmath", "PIL", "setuptools", "psutil", "zmq", "pandas", "scipy"}

// pythonExtras are parts of the standard library for GUIs and bundled pip,
// and ffmpeg, which a video package puts next to them.
var pythonExtras = []string{"tcl", "Lib/tkinter", "Lib/idlelib", "Lib/turtledemo", "Lib/ensurepip",
	"Lib/test", "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll", "external"}

// optionalBinaries are libraries inference never loads, relative to
// site-packages. cuDNN keeps only its graph API and runtime-compiled
// engines, which CUDNN_LIB_CONFIG=GRAPH_JIT_ONLY (runtimeEnv) selects.
// prune refuses to remove a library another remaining one imports.
var optionalBinaries = []string{
	"torch/lib/cudnn_adv64_9.dll",
	"torch/lib/cudnn_cnn64_9.dll",
	"torch/lib/cudnn_engines_precompiled64_9.dll",
	"torch/lib/cudnn_heuristic64_9.dll",
	"torch/lib/cudnn_ops64_9.dll",
	"torch/lib/cusolverMg64_12.dll",   // multi-GPU solver
	"torch/lib/nvrtc64_130_0.alt.dll", // alternate build of the runtime compiler
	"torch/lib/curand64_10.dll",       // host random API; sampling uses device-side RNG
	"torch/lib/nvperf_host.dll",       // profiler metrics
	"torch/lib/cufftw64_12.dll",       // FFTW interface to cuFFT; torch loads every DLL in its folder
	"torch/lib/nvJitLink_130_0.dll",   // imported only by the real cuSPARSE
	// Mixture-of-experts kernels; both models are dense.
	"vllm/_moe_C_stable_libtorch.pyd",
	// FlashAttention 2. Its loader catches the ImportError and reports FA2
	// unavailable; the models use Triton attention (2% slower on Index).
	"vllm/vllm_flash_attn/_vllm_fa2_C.pyd",
}

// unusedTrees are folders inference never reads, relative to site-packages:
// kernels for B200 and H100 data-center GPUs, PyNvVideoCodec examples,
// translations of country names, and other models' Mistral tokenizers.
var unusedTrees = []string{"vllm/third_party/fmha_sm100", "vllm/third_party/deep_gemm", "samples",
	"pycountry/locales", "mistral_common/data"}

// compilerTrees compile CUDA kernels on the user's machine (nvcc, NVVM and
// kernel sources for FlashInfer's JIT). That needs Visual Studio, which users
// do not have, and FlashInfer's JIT is off; Triton brings its own PTXAS.
var compilerTrees = []string{"nvidia/cu13/bin", "nvidia/cu13/nvvm",
	"flashinfer/data/csrc", "flashinfer/data/cutlass", "flashinfer/data/cccl",
	"flashinfer/data/include", "flashinfer/data/spdlog"}

// buildTrees are torch's C++ headers and CMake files, for compiling
// extensions and Inductor's C++ code. That needs Visual Studio, which users
// do not have; Triton kernels use Triton's own headers and TinyCC, and the
// humming kernels NVRTC compiles use nvidia/cu13/include, which stays.
// Together they were a fifth of the runtime's files.
var buildTrees = []string{"torch/include", "torch/share"}

// installRecords are .dist-info files only installers read. METADATA,
// entry_points.txt and licences stay, and so does RECORD: cuda.pathfinder
// finds the CUDA DLLs through it.
var installRecords = []string{"INSTALLER", "REQUESTED", "WHEEL", "direct_url.json"}

// exclude reports whether a runtime-relative path (slash-separated) is
// pruned, and why.
func exclude(rel string) (reason string, drop bool) {
	rel = strings.ReplaceAll(rel, "\\", "/")
	for _, p := range pythonExtras {
		if rel == p || strings.HasPrefix(rel, p+"/") {
			return "python-extras", true
		}
	}
	const sp = "Lib/site-packages/"
	if !strings.HasPrefix(rel, sp) {
		return "", false
	}
	rest := rel[len(sp):]
	top, _, _ := strings.Cut(rest, "/")
	lower := strings.ToLower(top)
	for _, p := range optionalPackages {
		if lower == p || (strings.HasPrefix(lower, p+"-") && strings.HasSuffix(lower, ".dist-info")) {
			return "optional-package", true
		}
	}
	for _, p := range testedPackages {
		if top == p && (strings.Contains(rest, "/tests/") || strings.HasSuffix(rest, "/tests")) {
			return "package-tests", true
		}
	}
	for _, p := range optionalBinaries {
		if rest == p {
			return "optional-binary", true
		}
	}
	for _, p := range compilerTrees {
		if rest == p || strings.HasPrefix(rest, p+"/") {
			return "kernel-compilers", true
		}
	}
	for _, p := range buildTrees {
		if rest == p || strings.HasPrefix(rest, p+"/") {
			return "build-files", true
		}
	}
	if info, name, ok := strings.Cut(rest, "/"); ok && strings.HasSuffix(info, ".dist-info") && slices.Contains(installRecords, name) {
		return "install-records", true
	}
	for _, p := range unusedTrees {
		if rest == p || strings.HasPrefix(rest, p+"/") {
			return "unused-files", true
		}
	}
	// Import libraries for linking C++ extensions; nothing is linked at run time.
	if strings.HasPrefix(rest, "torch/lib/") && (path.Ext(rest) == ".lib" || path.Ext(rest) == ".exp") {
		return "link-libraries", true
	}
	if path.Base(rest) == "__pycache__" || strings.Contains(rest, "/__pycache__/") {
		return "bytecode-cache", true // rebuilt on first import, inside the app folder
	}
	return "", false
}
