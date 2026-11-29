package main

import "testing"

func TestExclude(t *testing.T) {
	cases := map[string]bool{
		"Lib/tkinter/__init__.py":                                        true,
		"Lib/venv/__init__.py":                                           true,
		"Scripts/vllm.exe":                                               true,
		"DLLs/_tkinter.pyd":                                              true,
		"Lib/site-packages/torchaudio/__init__.py":                       true,
		"Lib/site-packages/torchaudio-2.11.0.dist-info":                  true,
		"Lib/site-packages/torchvision/__init__.py":                      true,
		"Lib/site-packages/flashinfer/__init__.py":                       true,
		"Lib/site-packages/humming/__init__.py":                          true,
		"Lib/site-packages/cuda/bindings/__init__.py":                    true,
		"Lib/site-packages/cuda_bindings-13.5.0.dist-info":               true,
		"Lib/site-packages/cuda_bindings.libs/foo.dll":                   true,
		"Lib/site-packages/nvidia/cu13/include/cuda_fp16.h":              true,
		"Lib/site-packages/nvidia_ml_py-13.615.71.dist-info/METADATA":    false, // pynvml stays
		"Lib/site-packages/pynvml.py":                                    false,
		"Lib/site-packages/PyWin32.chm":                                  true,
		"Lib/site-packages/pywin32.pth":                                  true,
		"Lib/site-packages/win32/win32api.pyd":                           true,
		"Lib/site-packages/grpc/_cython/cygrpc.pyd":                      true,
		"Lib/site-packages/opentelemetry/trace/__init__.py":              true,
		"Lib/site-packages/anthropic/__init__.py":                        true,
		"Lib/site-packages/hf_xet/hf_xet.pyd":                            true,
		"Lib/site-packages/include/cudnn_frontend.h":                     true,
		"include/Python.h":                                               false, // Triton TinyCC needs runtime/include
		"libs/python312.lib":                                             false, // Triton TinyCC needs runtime/libs
		"Lib/site-packages/triton/backends/nvidia/include/cuda.h":        false, // Triton PTXAS/TinyCC needs this
		"Lib/site-packages/triton/backends/amd/driver.py":                false, // triton.backends discovers all backend modules
		"Lib/site-packages/triton/backends/amd/include/hip/hip_runtime.h": true,
		"Lib/site-packages/triton/backends/amd/lib/oclc_abi_version_500.bc": true,
		"Lib/site-packages/openai/resources/chat.py":                     true,
		"Lib/site-packages/openai/types/chat/__init__.py":                false,
		"Lib/site-packages/PIL/_avif.cp312-win_amd64.pyd":                true,
		"Lib/site-packages/PIL/_imaging.cp312-win_amd64.pyd":             false,
		"Lib/site-packages/torch/lib/nvrtc64_130_0.dll":                  true,
		"Lib/site-packages/torch/lib/cudnn_graph64_9.dll":                true,
		"Lib/site-packages/torch/lib/cudnn64_9.dll":                      false, // imported by torch_cuda.dll
		"Lib/site-packages/torch/lib/cupti64_2025.3.0.dll":               false, // replaced by a stub, not removed
		"Lib/site-packages/numpy/_core/tests/test_a.py":                  true,
		"Lib/site-packages/torch/lib/torch_cuda.lib":                     true,
		"Lib/site-packages/torch/nn/functional.pyi":                      true,
		"Lib/site-packages/vllm/__pycache__/x.pyc":                       true,
		"Lib/site-packages/torch/lib/torch_cuda.dll":                     false,
		"Lib/site-packages/torch/testing/__init__.py":                    false, // torch imports it at run time
		"Lib/site-packages/numpy/testing/__init__.py":                    false,
		"Lib/site-packages/vllm/model_executor/models/x.py":              false,
		"Lib/site-packages/vllm/vllm_flash_attn/_vllm_fa2_C.pyd":         true,
		"Lib/site-packages/vllm/vllm_flash_attn/__init__.py":             false, // imported unconditionally
		"Lib/site-packages/vllm/third_party/deep_gemm/__init__.py":       true,
		"Lib/site-packages/vllm/benchmarks/throughput.py":                true,
		"Lib/site-packages/vllm/entrypoints/serve/instrumentator/static": true,
		"Lib/site-packages/torch/lib/cufft64_12.dll":                     false, // replaced by a stub, not removed
		"external/ffmpeg/avcodec.dll":                                    true,
		"python.exe":                                                     false,
		"Lib/test.py":                                                    false,
		"Lib/site-packages/torch/include/ATen/ATen.h":                    true,
		"Lib/site-packages/torch/share/cmake/Torch/TorchConfig.cmake":    true,
		"Lib/site-packages/pip/__init__.py":                              true,
		"Lib/site-packages/pip-25.3.dist-info":                           true,
		"Lib/site-packages/pipdeptree/__init__.py":                       false,
		"Lib/site-packages/torch-2.11.0.dist-info/WHEEL":                 true,
		"Lib/site-packages/torch-2.11.0.dist-info/INSTALLER":             true,
		"Lib/site-packages/torch-2.11.0.dist-info/RECORD":                true,
		"Lib/site-packages/torch-2.11.0.dist-info/METADATA":              false,
		"Lib/site-packages/vllm-0.32.0.dist-info/entry_points.txt":       false,
		"Lib/site-packages/vllm/WHEEL":                                   false,
		"Lib/site-packages/vllm/py.typed":                                true,
		"Lib/site-packages/vllm/model_executor/layers/fused_moe/configs/x.json": true,
		"Lib/site-packages/tvm_ffi/include/tvm/ffi/c_api.h":              true,
		"Lib/site-packages/winloop/loop.pyx":                             true,
		"Lib/lib2to3/__init__.py":                                        true,
		"Lib/site-packages/watchfiles/__init__.py":                       false, // imported unconditionally by vLLM SSL helper
		"Lib/site-packages/xgrammar/__init__.py":                         false, // structured output backend
		"Lib/site-packages/tvm_ffi/__init__.py":                          false,
		"Lib/site-packages/tvm_ffi/lib/tvm_ffi_testing.dll":              false, // imported by tvm_ffi/core.pyd
	}
	for rel, want := range cases {
		if _, got := exclude(rel); got != want {
			t.Errorf("exclude(%q) = %v, want %v", rel, got, want)
		}
	}
}
