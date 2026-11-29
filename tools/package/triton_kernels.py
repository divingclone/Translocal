"""Stage relocatable inference kernels from a release build's warm-up run."""
import base64
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

source, staging = map(Path, sys.argv[1:])
to_zip = staging.suffix.lower() == ".zip"
zf = None
if to_zip:
    staging.parent.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_STORED)

count = 0
for group in sorted(source.glob("*/__grp__*.json")):
    filename = group.name.removeprefix("__grp__")
    metadata = group.with_name(filename)
    binary = metadata.with_suffix(".cubin")
    members = json.loads(group.read_text(encoding="utf8"))["child_paths"]
    if binary.name not in members:
        continue
    # Use sibling files. The paths recorded by Triton point to the build
    # machine and cannot be used after extraction.
    info = json.loads(metadata.read_text(encoding="utf8"))
    key = base64.b32encode(bytes.fromhex(info["hash"])).decode().rstrip("=")
    if group.parent.name != key or filename not in members or info["target"]["backend"] != "cuda":
        sys.exit(f"inconsistent Triton cache group: {group}")
    # extern_libs is compiler metadata. The bundled runtime is the service
    # working directory; express its libdevice path relative to that root.
    for lib in info["extern_libs"]:
        if lib[0] != "libdevice" or Path(lib[1]).name != "libdevice.10.bc":
            sys.exit(f"unknown Triton external library in {metadata}")
        lib[1] = "Lib/site-packages/triton/backends/nvidia/lib/libdevice.10.bc"
    meta_bytes = json.dumps(info, separators=(",", ":")).encode("utf8")
    if zf is not None:
        zf.writestr(f"{key}/{binary.name}", binary.read_bytes())
        zf.writestr(f"{key}/{filename}", meta_bytes)
    else:
        dest = staging / key
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(binary, dest / binary.name)
        (dest / filename).write_bytes(meta_bytes)
    count += 1

if not count:
    if zf is not None:
        zf.close()
    sys.exit(f"no completed CUDA kernels in {source}")

tuned = 0
for entry in sorted(source.glob("*/*.autotune.json")):
    record = json.loads(entry.read_text(encoding="utf8"))
    profile = record.get("translocal_profile")
    if profile is None:
        continue  # Warm-up made by a runtime that did not record device identity.
    if (not re.fullmatch(r"[0-9a-f]{64}", profile)
            or not re.fullmatch(r"[A-Z2-7]{52}", entry.parent.name)
            or not record.get("configs_timings")):
        sys.exit(f"invalid Triton tuning record: {entry}")
    if zf is not None:
        zf.writestr(f"tuning/{profile[:24]}/{entry.parent.name}/{entry.name}", entry.read_bytes())
    else:
        dest = staging / "tuning" / profile[:24] / entry.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry, dest / entry.name)
    tuned += 1

if zf is not None:
    zf.close()
print(f"bundling {count} CUDA kernels and {tuned} device-specific tuning results")
