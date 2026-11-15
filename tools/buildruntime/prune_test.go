package main

import "testing"

func TestExclude(t *testing.T) {
	cases := map[string]bool{
		"Lib/tkinter/__init__.py":                                     true,
		"DLLs/_tkinter.pyd":                                           true,
		"Lib/site-packages/torchaudio/__init__.py":                    true,
		"Lib/site-packages/torchaudio-2.11.0.dist-info":               true,
		"Lib/site-packages/numpy/_core/tests/test_a.py":               true,
		"Lib/site-packages/torch/lib/torch_cuda.lib":                  true,
		"Lib/site-packages/vllm/__pycache__/x.pyc":                    true,
		"Lib/site-packages/torch/lib/torch_cuda.dll":                  false,
		"Lib/site-packages/torch/testing/__init__.py":                 false, // torch imports it at run time
		"Lib/site-packages/numpy/testing/__init__.py":                 false,
		"Lib/site-packages/vllm/model_executor/models/x.py":           false,
		"Lib/site-packages/torchvision/__init__.py":                   false, // vLLM's Qwen3.5 module imports it
		"Lib/site-packages/vllm/vllm_flash_attn/_vllm_fa2_C.pyd":      true,
		"Lib/site-packages/vllm/vllm_flash_attn/__init__.py":          false, // imported unconditionally
		"Lib/site-packages/vllm/third_party/deep_gemm/__init__.py":    true,
		"Lib/site-packages/cuda_bindings-13.5.0.dist-info":            false, // humming kernels import CUDA Python
		"Lib/site-packages/torch/lib/cufft64_12.dll":                  false, // replaced by a stub, not removed
		"external/ffmpeg/avcodec.dll":                                 true,
		"python.exe":                                                  false,
		"Lib/test.py":                                                 false,
		"Lib/site-packages/torch/include/ATen/ATen.h":                 true,
		"Lib/site-packages/torch/share/cmake/Torch/TorchConfig.cmake": true,
		"Lib/site-packages/nvidia/cu13/include/cuda_fp16.h":           false, // humming's NVRTC kernels include it
		"Lib/site-packages/pip/__init__.py":                           true,
		"Lib/site-packages/pip-25.3.dist-info":                        true,
		"Lib/site-packages/pipdeptree/__init__.py":                    false,
		"Lib/site-packages/torch-2.11.0.dist-info/WHEEL":              true,
		"Lib/site-packages/torch-2.11.0.dist-info/INSTALLER":          true,
		"Lib/site-packages/torch-2.11.0.dist-info/RECORD":             false, // cuda.pathfinder finds DLLs through it
		"Lib/site-packages/torch-2.11.0.dist-info/METADATA":           false,
		"Lib/site-packages/vllm-0.32.0.dist-info/entry_points.txt":    false,
		"Lib/site-packages/vllm/WHEEL":                                false,
	}
	for rel, want := range cases {
		if _, got := exclude(rel); got != want {
			t.Errorf("exclude(%q) = %v, want %v", rel, got, want)
		}
	}
}
