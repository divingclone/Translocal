package main

import (
	"path"
	"slices"
	"strings"
)

// The bundled runtime only serves text translation models. These rules drop
// files that inference never loads, to keep the portable ZIP small and cut
// Windows Defender / unpack overhead. Every rule must keep the smoke test
// and real model starts passing; when in doubt, keep the file.

// optionalPackages are site-packages entries (and their .dist-info) for
// audio, video, image, tracing, debugging, and unused kernel/CLI features.
var optionalPackages = []string{
	// Media, vision, and JIT/compiler toolchains unused by text translation.
	"torchaudio", "torchcodec", "torchvision", "pynvvideocodec", "cv2", "opencv_python_headless",
	"numba", "llvmlite", "llvmlite.libs", "z3", "z3_solver", "tilelang",
	// CuTe DSL, FlashInfer, Humming, and CUDA Python bindings: all supported
	// translation variants use CUTLASS/Marlin in vllm/_C_stable_libtorch.pyd
	// and Triton (which brings its own headers, TinyCC and PTXAS).
	"nvidia_cutlass_dsl", "nvidia_cutlass_dsl_libs_base", "nvidia_cutlass_dsl_libs_core",
	"nvidia_cutlass_dsl_libs_cu12", "nvidia_cutlass_dsl_libs_cu13", "nvidia_cutlass_dsl_packages.pth",
	"quack", "quack_kernels",
	"flashinfer", "flashinfer_python",
	"humming", "humming_kernels",
	"cuda", "cuda_bindings", "cuda_bindings.libs", "cuda_core", "cuda_core.libs",
	"cuda_pathfinder", "cuda_python", "cuda_tile",
	// nvidia/cu13 headers and dist-infos (nvidia_ml_py for pynvml stays).
	"nvidia", "nvidia_cuda_cccl", "nvidia_cuda_crt", "nvidia_cuda_nvcc",
	"nvidia_cuda_nvrtc", "nvidia_cuda_runtime", "nvidia_nvvm",
	// cuDNN's Python frontend and xformers (unused on Windows).
	"cudnn", "nvidia_cudnn_frontend", "xformers",
	// gRPC / OpenTelemetry tracing (optional; vllm/tracing/otel.py catches ImportError).
	"grpc", "grpcio", "google", "googleapis_common_protos", "protobuf",
	"opentelemetry", "opentelemetry_api", "opentelemetry_exporter_http_transport",
	"opentelemetry_exporter_otlp", "opentelemetry_exporter_otlp_common",
	"opentelemetry_exporter_otlp_proto_common", "opentelemetry_exporter_otlp_proto_grpc",
	"opentelemetry_exporter_otlp_proto_http", "opentelemetry_proto", "opentelemetry_sdk",
	"opentelemetry_semantic_conventions", "opentelemetry_semantic_conventions_ai",
	// pywin32 COM/MFC stack (torch/_appdirs.py has a ctypes fallback; also removes pywin32.pth).
	"pywin32", "pywin32_system32", "win32", "win32com", "win32comext",
	"pythonwin", "adodbapi", "isapi",
	"pywin32.pth", "pywin32.version.txt", "pywin32.chm", "pythoncom.py", "pywintypes.py",
	// Offline / unused structured-output backends (xgrammar + tvm_ffi stay).
	"hf_xet", "cryptography",
	"llguidance", "outlines_core", "lmformatenforcer", "lm_format_enforcer",
	// Unused client SDKs, CLI formatters, and build-time code generators.
	"anthropic", "mistral_common", "pycountry",
	"pygments", "sentry_sdk", "rignore", "supervisor",
	"rich", "rich_toolkit", "typer", "shellingham", "markdown_it", "markdown_it_py", "mdurl",
	"mcp", "mcp_types", "dns", "dnspython",
	"fastar", "fastapi_cloud_cli",
	"torch_c_dlpack_ext",
	// The runtime never installs packages; uv installs them at build time.
	"pip",
}

// stubbedLibraries are CUDA libraries torch links to but text inference never
// calls; build replaces each with a stub DLL (stubdll.go) exporting what the
// remaining binaries import from it.
var stubbedLibraries = []string{
	"torch/lib/cufft64_12.dll",
	"torch/lib/cusparse64_12.dll",
	"torch/lib/cusolver64_12.dll",
	"torch/lib/cupti64_2025.3.0.dll",
}

// testedPackages ship their own test suites inside the package.
var testedPackages = []string{"numpy", "sympy", "networkx", "mpmath", "PIL", "setuptools", "psutil", "zmq", "pandas", "scipy"}

// pythonExtras are parts of the standard library for GUIs, venv, CLI wrappers
// and bundled pip, plus ffmpeg placed by video packages.
var pythonExtras = []string{"tcl", "Lib/tkinter", "Lib/idlelib", "Lib/turtledemo", "Lib/ensurepip",
	"Lib/test", "Lib/venv", "Lib/lib2to3", "Scripts", "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll", "external"}

// optionalBinaries are libraries inference never loads, relative to
// site-packages. prune refuses to remove a library another remaining one imports.
// Removing unused DLLs from torch/lib also speeds up `import torch`, which
// eagerly calls LoadLibrary on every DLL in that folder.
var optionalBinaries = []string{
	"torch/lib/cudnn_adv64_9.dll",
	"torch/lib/cudnn_cnn64_9.dll",
	"torch/lib/cudnn_engines_precompiled64_9.dll",
	"torch/lib/cudnn_engines_runtime_compiled64_9.dll",
	"torch/lib/cudnn_graph64_9.dll",
	"torch/lib/cudnn_heuristic64_9.dll",
	"torch/lib/cudnn_ops64_9.dll",
	"torch/lib/cusolverMg64_12.dll",   // multi-GPU solver
	"torch/lib/caffe2_nvrtc.dll",      // NVRTC bridge, unused
	"torch/lib/nvrtc64_130_0.dll",     // CUDA runtime compiler (humming pruned; Triton uses PTXAS)
	"torch/lib/nvrtc64_130_0.alt.dll", // alternate build of the runtime compiler
	"torch/lib/nvrtc-builtins64_130.dll",
	"torch/lib/curand64_10.dll",     // host random API; sampling uses device-side RNG
	"torch/lib/nvperf_host.dll",     // profiler metrics
	"torch/lib/cufftw64_12.dll",     // FFTW interface to cuFFT; torch loads every DLL in its folder
	"torch/lib/nvJitLink_130_0.dll", // imported only by the real cuSPARSE
	"torch/bin/protoc.exe",
	// Mixture-of-experts, FlashKDA and optional QuTLASS kernels; not used by supported dense models.
	"vllm/_moe_C_stable_libtorch.pyd",
	"vllm/_flashkda_C.pyd",
	"vllm/_qutlass_C.cp312-win_amd64.pyd",
	// FlashAttention 2. Its loader catches the ImportError and reports FA2
	// unavailable; the models use Triton attention (2% slower on Index).
	"vllm/vllm_flash_attn/_vllm_fa2_C.pyd",
	// Unused Pillow image codec plugins (_imaging and _imagingft stay).
	"PIL/_avif.cp312-win_amd64.pyd",
	"PIL/_webp.cp312-win_amd64.pyd",
	"PIL/_imagingcms.cp312-win_amd64.pyd",
	"PIL/_imagingtk.cp312-win_amd64.pyd",
}

// unusedTrees are folders inference never reads, relative to site-packages.
var unusedTrees = []string{
	"vllm/third_party/fmha_sm100",
	"vllm/third_party/deep_gemm",
	"vllm/benchmarks",
	"vllm/entrypoints/serve/instrumentator/static",
	"vllm/model_executor/layers/fused_moe/configs",
	"vllm/model_executor/layers/quantization/utils/configs",
	"vllm/kernels/helion/configs",
	"openai/resources",
	"triton/backends/amd/include",
	"triton/backends/amd/lib",
	"tvm_ffi/include",
	"tvm_ffi/src",
	"tvm_ffi/cmake",
	"tvm_ffi/cython",
	"pkg_resources/tests",
	"include", // leftover cudnn_frontend C++ headers under site-packages
	"samples",
	"pycountry/locales",
	"mistral_common/data",
}

// compilerTrees compile CUDA kernels on the user's machine (nvcc, NVVM and
// kernel sources for FlashInfer's JIT). That needs Visual Studio, which users
// do not have, and FlashInfer's JIT is off; Triton brings its own PTXAS.
var compilerTrees = []string{"nvidia/cu13/bin", "nvidia/cu13/nvvm",
	"flashinfer/data/csrc", "flashinfer/data/cutlass", "flashinfer/data/cccl",
	"flashinfer/data/include", "flashinfer/data/spdlog"}

// buildTrees are torch's C++ headers and CMake files, for compiling
// extensions and Inductor's C++ code. That needs Visual Studio, which users
// do not have; Triton kernels use Triton's own headers and TinyCC.
var buildTrees = []string{"torch/include", "torch/share"}

// installRecords are .dist-info files only installers read. METADATA,
// entry_points.txt and licences stay.
var installRecords = []string{"INSTALLER", "REQUESTED", "WHEEL", "RECORD", "direct_url.json"}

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
	if (strings.HasPrefix(rest, "torch/lib/") || strings.HasPrefix(rest, "numpy/")) && (path.Ext(rest) == ".lib" || path.Ext(rest) == ".exp") {
		return "link-libraries", true
	}
	// Type-checking stubs and markers are never imported at run time.
	if path.Ext(rest) == ".pyi" || path.Base(rest) == "py.typed" {
		return "type-stubs", true
	}
	// Cython sources are build-time only.
	switch path.Ext(rest) {
	case ".pxd", ".pyx", ".pxi":
		return "build-files", true
	}
	if path.Base(rest) == "__pycache__" || strings.Contains(rest, "/__pycache__/") {
		return "bytecode-cache", true // rebuilt on first import, inside the app folder
	}
	return "", false
}
