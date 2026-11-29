package main

import "testing"

func TestClassifySiteFile(t *testing.T) {
	cases := map[string]siteAction{
		// Archive into translocal-site.zip
		"vllm/__init__.py":                                                        siteArchive,
		"vllm/model_executor/models/qwen3_5.py":                                   siteArchive,
		"torch/nn/functional.py":                                                  siteArchive,
		"transformers/models/qwen3_5/configuration_qwen3_5.py":                    siteArchive,
		"openai/types/chat/chat_completion.py":                                    siteArchive,
		"jsonschema_specifications/schemas/draft202012/metaschema.json":           siteArchive,
		"torch-2.11.0+cu130.dist-info/METADATA":                                   siteArchive,
		"vllm-0.32.0+cu132.dist-info/entry_points.txt":                            siteArchive,
		"vllm-0.32.0+cu132.dist-info/LICENSE":                                     siteArchive,
		"translocal_vllm-1.0.dist-info/entry_points.txt":                          siteArchive,
		"pynvml.py":                                                               siteArchive,
		// Keep on disk
		"torch/lib/torch_cuda.dll":                                                siteKeepOnDisk,
		"torch/_C.cp312-win_amd64.pyd":                                            siteKeepOnDisk,
		"vllm/_C_stable_libtorch.pyd":                                             siteKeepOnDisk,
		"triton/runtime/cache.py":                                                 siteKeepOnDisk,
		"triton/runtime/tcc/tcc.exe":                                              siteKeepOnDisk,
		"triton/backends/nvidia/include/cuda.h":                                   siteKeepOnDisk,
		"translocal_vllm/code_bundle.py":                                          siteKeepOnDisk,
		"_translocal.pth":                                                         siteKeepOnDisk,
		"distutils-precedence.pth":                                                siteKeepOnDisk,
		"transformers/models/.translocal-exports.json":                            siteKeepOnDisk,
		"torch/_inductor/kernel/templates/triton_mm.py.jinja":                     siteKeepOnDisk,
		"torch/_inductor/codegen/aoti_runtime/interface.cpp":                      siteKeepOnDisk,
		"torch/csrc/inductor/aoti_runtime/model.h":                                siteKeepOnDisk,
		"vllm/transformers_utils/chat_templates/template_chatml.jinja":            siteKeepOnDisk,
		"vllm/model_executor/layers/mamba/ops/configs/selective_state_update/x.json": siteKeepOnDisk,
		"certifi/cacert.pem":                                                      siteKeepOnDisk,
		"compressed_tensors/transform/utils/hadamards.safetensors":                siteKeepOnDisk,
		"sentencepiece/sentencepiece_model.bin":                                   siteKeepOnDisk,
		"tvm_ffi/lib/tvm_ffi_testing.dll":                                         siteKeepOnDisk,
		// Drop
		"vllm/__pycache__/envs.cpython-312.pyc":                                   siteDrop,
		"triton/runtime/__pycache__/cache.cpython-312.pyc":                        siteDrop,
		"vllm/py.typed":                                                           siteDrop,
		"torch/nn/functional.pyi":                                                 siteDrop,
		"torch-2.11.0+cu130.dist-info/RECORD":                                     siteDrop,
		"vllm/model_executor/layers/fused_moe/configs/E=8.json":                   siteDrop,
		"vllm/model_executor/layers/quantization/utils/configs/x.json":            siteDrop,
		"tvm_ffi/include/tvm/ffi/c_api.h":                                         siteDrop,
		"winloop/loop.pyx":                                                        siteDrop,
		"numpy/_core/lib/npymath.lib":                                             siteDrop,
		"setuptools/cli-64.exe":                                                   siteDrop,
	}
	for rel, want := range cases {
		if got := classifySiteFile(rel); got != want {
			t.Errorf("classifySiteFile(%q) = %v, want %v", rel, got, want)
		}
	}
}

func TestPydShadowedPyPath(t *testing.T) {
	cases := map[string]string{
		"zmq/backend/cython/_zmq.pyd":                 "zmq/backend/cython/_zmq.py",
		"charset_normalizer/md.cp312-win_amd64.pyd":   "charset_normalizer/md.py",
		"_cffi_backend.cp312-win_amd64.pyd":           "_cffi_backend.py",
	}
	for pyd, want := range cases {
		got, ok := pydShadowedPyPath(pyd)
		if !ok || got != want {
			t.Errorf("pydShadowedPyPath(%q) = (%q, %v), want (%q, true)", pyd, got, ok, want)
		}
	}
	if _, ok := pydShadowedPyPath("torch/lib/torch_cuda.dll"); ok {
		t.Error("expected .dll not to shadow a .py file")
	}
}
