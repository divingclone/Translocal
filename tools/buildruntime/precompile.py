"""Compiles the Python modules a translation service imports.

Without bytecode the first start spends over a minute compiling some 6,000
modules. The bytecode is checked against a hash of its source rather than
the source's timestamp, which ZIP tools restore with different precision.
Modules imported only in rare cases are compiled when first used.
"""
import importlib
import py_compile
import sys
import warnings

warnings.filterwarnings("ignore")

# What the API server and the engine process import for the supported
# models, quantizations and kernels.
ENTRY_POINTS = [
    "vllm.entrypoints.cli.main",
    "vllm.entrypoints.launchers.api_server.entry",
    "vllm.entrypoints.launchers.cli_args",
    "vllm.v1.engine.core",
    "vllm.v1.worker.gpu_worker",
    "vllm.v1.sample.sampler",
    "vllm.model_executor.models.llama",
    "vllm.model_executor.models.qwen3_5",
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors",
    "vllm.v1.attention.backends.triton_attn",
    "vllm.v1.attention.backends.flash_attn",
    "translocal_vllm.hunyuan",
    "translocal_vllm.parallel_start",
    "torch._inductor.compile_fx",
    "torch._inductor.codecache",
    "triton.compiler.compiler",
    "transformers.tokenization_utils_fast",
]

failed = []
for name in ENTRY_POINTS:
    try:
        importlib.import_module(name)
    except Exception as e:  # report, but compile what did load
        failed.append(f"{name}: {type(e).__name__}: {e}")

compiled = 0
for module in list(sys.modules.values()):
    path = getattr(module, "__file__", None)
    if not path or not path.endswith(".py"):
        continue
    try:
        py_compile.compile(path, doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
        compiled += 1
    except Exception:
        pass
print(f"precompiled {compiled} modules")
if failed:
    # These are what the service imports: failing here means it would fail
    # to start, as when pruning removed something they need.
    sys.exit("could not import:\n  " + "\n  ".join(failed))
