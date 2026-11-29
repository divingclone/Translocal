"""Read packaged kernels and device-specific tuning results on a Triton cache miss."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import zipfile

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


class _ZipKernelStore:
    """Thread-safe reader for runtime/triton-kernels.zip."""

    def __init__(self, zip_path: Path):
        self._lock = threading.Lock()
        self._zf = zipfile.ZipFile(zip_path, "r")
        self._names = frozenset(self._zf.namelist())

    def contains(self, name: str) -> bool:
        return name in self._names

    def read(self, name: str) -> bytes:
        with self._lock:
            return self._zf.read(name)


def _open_zip_store(zip_path: Path):
    if not zip_path.is_file():
        return None
    try:
        return _ZipKernelStore(zip_path)
    except (OSError, zipfile.BadZipFile):
        return None


class TranslationKernelCache(FileCacheManager):
    bundled = Path(sys.prefix, "triton-kernels")
    bundled_zip = Path(sys.prefix, "triton-kernels.zip")
    _zip_store = _open_zip_store(bundled_zip)
    has_bundle = _zip_store is not None or bundled.is_dir()

    def get_file(self, filename):
        path = super().get_file(filename)
        if path is None and self.has_bundle and filename.endswith(".autotune.json"):
            profile = tuning_profile(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
            if profile:
                if self._zip_store is not None:
                    member = f"tuning/{profile[:24]}/{self.key}/{filename}"
                    if self._zip_store.contains(member):
                        data = self._zip_store.read(member).decode("utf8")
                        return super().put(data, filename, binary=False)
                else:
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
        if self._zip_store is not None:
            meta_member = f"{self.key}/{filename}"
            binary_name = f"{filename[:-5]}.cubin"
            bin_member = f"{self.key}/{binary_name}"
            if self._zip_store.contains(meta_member) and self._zip_store.contains(bin_member):
                meta_text = self._zip_store.read(meta_member).decode("utf8")
                bin_bytes = self._zip_store.read(bin_member)
                meta_path = super().put(meta_text, filename, binary=False)
                bin_path = super().put(bin_bytes, binary_name, binary=True)
                files = {filename: meta_path, binary_name: bin_path}
                super().put_group(filename, files)
                return files
            return None

        metadata = self.bundled / self.key / filename
        binary = metadata.with_suffix(".cubin")
        if metadata.is_file() and binary.is_file():
            return {filename: str(metadata), binary.name: str(binary)}
        return None
