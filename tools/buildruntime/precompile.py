"""Compiles the Python modules a translation service imports.

Without bytecode the first start spends over a minute compiling some 6,000
modules. Those the service imports go into one bundle file, which spares
each process thousands of file opens (translocal_vllm/code_bundle.py). The
build and `-update` regenerate it from source.
"""
import importlib
import importlib.util
import os
import py_compile
import subprocess
import sys
import warnings
from importlib.machinery import SourceFileLoader
from pathlib import Path

from translocal_vllm import code_bundle

warnings.filterwarnings("ignore")

# Ask the pinned registry to produce its normal, source-hashed JSON in
# runtime/modelinfos (also inherited by its inspection subprocess).
os.environ["VLLM_CACHE_ROOT"] = sys.prefix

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
    "vllm.model_executor.models.qwen3_5_mtp",
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors",
    "vllm.v1.attention.backends.triton_attn",
    "vllm.v1.attention.backends.flash_attn",
    "translocal_vllm.hunyuan",
    "translocal_vllm.parallel_start",
    "translocal_vllm.triton_cache",
    "torch._inductor.compile_fx",
    "torch._inductor.codecache",
    "triton.compiler.compiler",
    "transformers.tokenization_utils_fast",
]

failed = []
for name in ENTRY_POINTS:
    try:
        importlib.import_module(name)
    except Exception as e:
        failed.append(f"{name}: {type(e).__name__}: {e}")

if failed:
    sys.exit("could not import:\n  " + "\n  ".join(failed))

from translocal_vllm import register
from translocal_vllm.model_index import build as build_model_index
from vllm import ModelRegistry

build_model_index()
register()
for arch in ("HunYuanDenseV1ForCausalLM", "Qwen3_5ForConditionalGeneration", "Qwen3_5MTP"):
    model = ModelRegistry.models[arch]
    model.inspect_model_cls()
    source = importlib.util.find_spec(model.module_name).origin
    if model._load_modelinfo_from_cache(model._get_modelinfo_module_hash(Path(source))) is None:
        sys.exit(f"missing or stale bundled model info for {arch}")

# Bundle what the imports above loaded (code_bundle.py), except modules
# Python imports before site-packages' .pth files install the bundle.
startup = set(subprocess.run([sys.executable, "-I", "-c", "import sys; print(*sys.modules)"],
                             capture_output=True, text=True, check=True).stdout.split())
prefix = os.path.normcase(os.path.join(sys.prefix, ""))
hot = [name for name, module in list(sys.modules.items())
       if name not in startup and (spec := getattr(module, "__spec__", None)) is not None
       and spec.name == name and isinstance(spec.loader, SourceFileLoader)
       and spec.origin.endswith(".py") and os.path.normcase(spec.origin).startswith(prefix)]
bundled = {os.path.normcase(os.path.join(sys.prefix, entry[0])) for entry in code_bundle.build(hot).values()}

# Their bytecode files are now redundant. Other bytecode written by the
# imports above (subprocesses, unloaded modules) is checked against a hash
# of its source, which survives ZIP tools changing timestamps.
compiled = 0
for cached in Path(sys.prefix, "Lib").rglob(f"*.{sys.implementation.cache_tag}.pyc"):
    if cached.parent.name != "__pycache__":
        continue
    source = importlib.util.source_from_cache(str(cached))
    if os.path.normcase(source) in bundled:
        cached.unlink()
    elif os.path.isfile(source):
        py_compile.compile(source, doraise=True, dfile=os.path.relpath(source, sys.prefix),
                           invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
        compiled += 1
print(f"bundled {len(bundled)} modules, precompiled {compiled} more")
