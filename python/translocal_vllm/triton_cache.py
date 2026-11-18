"""Read packaged kernels and device-specific tuning results on a Triton cache miss."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

from triton.runtime.cache import FileCacheManager


@lru_cache(maxsize=8)
def tuning_profile(uuid):
    """Different cards can share an SM architecture but prefer different tiles."""
    if not uuid.startswith("GPU-") or "," in uuid:
        return None
    from vllm.utils.import_utils import import_pynvml

    nvml = import_pynvml()
    try:
        nvml.nvmlInit()
        try:
            device = nvml.nvmlDeviceGetHandleByUUID(uuid)
            identity = [nvml.nvmlDeviceGetName(device), nvml.nvmlDeviceGetCudaComputeCapability(device),
                        nvml.nvmlDeviceGetMemoryInfo(device).total, nvml.nvmlSystemGetDriverVersion()]
        finally:
            nvml.nvmlShutdown()
    except (OSError, nvml.NVMLError):
        return None
    return hashlib.sha256(json.dumps(identity).encode("utf8")).hexdigest()


class TranslationKernelCache(FileCacheManager):
    bundled = Path(sys.prefix, "triton-kernels")
    has_bundle = bundled.is_dir()

    def get_file(self, filename):
        path = super().get_file(filename)
        if path is None and self.has_bundle and filename.endswith(".autotune.json"):
            profile = tuning_profile(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
            if profile:
                candidate = self.bundled / "tuning" / profile[:24] / self.key / filename
                if candidate.is_file():
                    return str(candidate)
        return path

    def put(self, data, filename, binary=True):
        if filename.endswith(".autotune.json"):
            profile = tuning_profile(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
            if profile:
                record = json.loads(data)
                record["translocal_profile"] = profile
                data = json.dumps(record, separators=(",", ":"))
        return super().put(data, filename, binary)

    def get_group(self, filename):
        group = super().get_group(filename)
        if group is not None or not self.has_bundle or not filename.endswith(".json"):
            return group

        # Triton has already keyed this lookup on its compiler, source,
        # target GPU and options. Only use a complete matching pair.
        metadata = self.bundled / self.key / filename
        binary = metadata.with_suffix(".cubin")
        if metadata.is_file() and binary.is_file():
            return {filename: str(metadata), binary.name: str(binary)}
        return None
