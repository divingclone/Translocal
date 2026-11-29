"""Serve the runtime's Python modules from memory-mapped bundles.

The API server and the engine each import over 5,000 modules. Opening their
files one by one costs Windows seconds per process, and shipping 14,000+ loose
``.py`` files makes extracting, moving and deleting the portable folder slow.

This module supports complementary single-file bundles in ``sys.prefix``:

- ``translocal-code.bin``: precompiled bytecode for hot modules (built by
  ``precompile.py``). Loaded via mmap with zero filesystem stats.
- ``translocal-site.zip`` (and ``python312.zip`` for stdlib): uncompressed
  (STORE) archives holding the source files, cold modules, ``.dist-info``
  metadata and pure-Python resources. Mapped once via mmap for lock-free,
  thread-safe reads while preserving real ``Lib/site-packages/...`` ``__file__``
  and ``__path__`` values so mixed packages (``torch``, ``vllm``, ``numpy``,
  ...) still find their on-disk ``.pyd`` / ``.dll`` binaries.
- ``translocal-site.idx``: optional prebuilt marshal index for the zip archives
  so process startup avoids parsing the zip central directory in Python.

Both expanded development runtimes and compacted release runtimes use the exact
same loader seamlessly.
"""
import _imp
import marshal
import mmap
import os
import sys
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from importlib.util import MAGIC_NUMBER, spec_from_file_location

PATH = os.path.join(sys.prefix, "translocal-code.bin")
SITE_ZIP_PATH = os.path.join(sys.prefix, "translocal-site.zip")
SITE_IDX_PATH = os.path.join(sys.prefix, "translocal-site.idx")
STDLIB_ZIP_PATH = os.path.join(
    sys.prefix, f"python{sys.version_info.major}{sys.version_info.minor}.zip"
)

_HEADER = b"TLCODE1\0" + MAGIC_NUMBER
_IDX_HEADER = b"TLSITE1\0" + MAGIC_NUMBER
_PREFIX_ABS = os.path.abspath(sys.prefix)
_PREFIX_NORM = os.path.normcase(_PREFIX_ABS)
_LIB_DIR_ABS = os.path.join(_PREFIX_ABS, "Lib")
_LIB_DIR_NORM = os.path.normcase(_LIB_DIR_ABS)
_SITE_DIR = os.path.join(_LIB_DIR_ABS, "site-packages")
_SITE_DIR_NORM = os.path.normcase(_SITE_DIR)

_index = {}  # module name -> (path relative to sys.prefix, is package, offset, size)
_data = None

# Each mapped zip stores: rel_posix_path -> (data_offset, comp_size, compress_type)
_site_mv = None
_site_files = {}  # posix rel path inside site-packages -> (offset, size, method)
_site_modules = {}  # module name -> (posix rel path, is_package)
_site_ns = {}  # namespace pkg name -> posix rel dir
_site_children = {}  # posix rel dir ("" for root) -> tuple of child names

_stdlib_mv = None
_stdlib_files = {}  # posix rel path inside Lib/ -> (offset, size, method)

_installed = False


def _mmap_readonly(path):
    try:
        with open(path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        return None
    return memoryview(mm)


def _index_zip(path, mv):
    """Parse a zip archive's entries into {filename: (data_off, size, method)}."""
    import struct
    import zipfile

    files = {}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                off = info.header_offset
                fname_len, extra_len = struct.unpack_from("<HH", mv, off + 26)
                data_off = off + 30 + fname_len + extra_len
                files[info.filename] = (data_off, info.compress_size, info.compress_type)
    except (OSError, zipfile.BadZipFile, struct.error, ValueError):
        return {}
    return files


def _read_entry(mv, entry):
    off, size, method = entry
    raw = bytes(mv[off:off + size])
    if method == 0:  # ZIP_STORED
        return raw
    if method == 8:  # ZIP_DEFLATED
        import zlib

        return zlib.decompress(raw, -15)
    raise OSError(f"unsupported zip compression method {method}")


def _lookup_zip_bytes(filepath):
    """Resolve an absolute or sys.prefix-relative path inside our mapped zips."""
    if not _site_files and not _stdlib_files:
        return None
    p = os.path.abspath(os.fspath(filepath))
    p_norm = os.path.normcase(p)
    if _site_files:
        prefix = _SITE_DIR_NORM + os.sep
        if p_norm.startswith(prefix):
            rel = p[len(_SITE_DIR) + 1:].replace("\\", "/")
            entry = _site_files.get(rel)
            if entry is not None:
                return _read_entry(_site_mv, entry)
    if _stdlib_files:
        prefix = _LIB_DIR_NORM + os.sep
        if p_norm.startswith(prefix):
            rel = p[len(_LIB_DIR_ABS) + 1:].replace("\\", "/")
            entry = _stdlib_files.get(rel)
            if entry is not None:
                return _read_entry(_stdlib_mv, entry)
    return None


def exists(filepath) -> bool:
    """Return True if filepath exists on disk or inside a mapped zip archive."""
    p = os.fspath(filepath)
    if os.path.exists(p):
        return True
    if not _site_files and not _stdlib_files:
        return False
    ap = os.path.abspath(p)
    p_norm = os.path.normcase(ap)
    if _site_files:
        prefix = _SITE_DIR_NORM + os.sep
        if p_norm.startswith(prefix):
            rel = ap[len(_SITE_DIR) + 1:].replace("\\", "/")
            return rel in _site_files or rel.rstrip("/") in _site_children
    if _stdlib_files:
        prefix = _LIB_DIR_NORM + os.sep
        if p_norm.startswith(prefix):
            rel = ap[len(_LIB_DIR_ABS) + 1:].replace("\\", "/")
            return rel in _stdlib_files
    return False


def read_bytes(filepath) -> bytes | None:
    """Read bytes from disk if present, else from a mapped zip archive."""
    p = os.fspath(filepath)
    if os.path.isfile(p):
        with open(p, "rb") as f:
            return f.read()
    return _lookup_zip_bytes(p)


def read_text(filepath, encoding: str = "utf-8") -> str | None:
    """Read universal-newline text from disk if present, else from a mapped zip."""
    p = os.fspath(filepath)
    if os.path.isfile(p):
        with open(p, encoding=encoding) as f:
            return f.read()
    raw = _lookup_zip_bytes(p)
    if raw is None:
        return None
    return raw.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")


def list_dir(dirpath):
    """Return [(name, is_dir, full_path), ...] from disk and/or translocal-site.zip."""
    p = os.path.abspath(os.fspath(dirpath))
    entries = {}
    if os.path.isdir(p):
        with os.scandir(p) as it:
            for e in it:
                entries[e.name] = (e.name, e.is_dir(), e.path)
    if _site_children:
        p_norm = os.path.normcase(p)
        if p_norm == _SITE_DIR_NORM:
            rel = ""
        elif p_norm.startswith(_SITE_DIR_NORM + os.sep):
            rel = p[len(_SITE_DIR) + 1:].replace("\\", "/").rstrip("/")
        else:
            rel = None
        if rel is not None and rel in _site_children:
            prefix = f"{rel}/" if rel else ""
            for child in _site_children[rel]:
                if child not in entries:
                    child_rel = prefix + child
                    entries[child] = (child, child_rel in _site_children, os.path.join(p, child))
    return [entries[k] for k in sorted(entries)]


class _ZipTraversable:
    """Traversable for importlib.resources.files() over disk + mapped site zip."""

    def __init__(self, rel_path: str):
        self._rel = rel_path.strip("/")

    def _disk_path(self) -> str:
        return os.path.join(_SITE_DIR, self._rel.replace("/", os.sep)) if self._rel else _SITE_DIR

    @property
    def name(self) -> str:
        if not self._rel:
            return ""
        return self._rel.rsplit("/", 1)[-1]

    def is_file(self) -> bool:
        return os.path.isfile(self._disk_path()) or self._rel in _site_files

    def is_dir(self) -> bool:
        return os.path.isdir(self._disk_path()) or self._rel in _site_children

    def iterdir(self):
        from pathlib import Path

        seen = set()
        disk = self._disk_path()
        prefix = f"{self._rel}/" if self._rel else ""
        if os.path.isdir(disk):
            with os.scandir(disk) as it:
                for e in it:
                    seen.add(e.name)
                    if e.is_file():
                        yield Path(e.path)
                    else:
                        yield _ZipTraversable(prefix + e.name)
        for child in _site_children.get(self._rel, ()):
            if child not in seen:
                yield _ZipTraversable(prefix + child)

    def joinpath(self, *descendants):
        from pathlib import Path

        parts = [self._rel] if self._rel else []
        for d in descendants:
            s = str(d).replace("\\", "/").strip("/")
            if s:
                parts.append(s)
        rel = "/".join(parts)
        disk = os.path.join(_SITE_DIR, rel.replace("/", os.sep)) if rel else _SITE_DIR
        if os.path.isfile(disk):
            return Path(disk)
        return _ZipTraversable(rel)

    __truediv__ = joinpath

    def open(self, mode="r", *args, **kwargs):
        import io

        disk = self._disk_path()
        if os.path.isfile(disk):
            return open(disk, mode, *args, **kwargs)
        entry = _site_files.get(self._rel)
        if entry is None:
            raise FileNotFoundError(self._rel)
        raw = _read_entry(_site_mv, entry)
        bio = io.BytesIO(raw)
        if "b" in mode:
            return bio
        return io.TextIOWrapper(bio, *args, **kwargs)

    def read_bytes(self) -> bytes:
        disk = self._disk_path()
        if os.path.isfile(disk):
            with open(disk, "rb") as f:
                return f.read()
        entry = _site_files.get(self._rel)
        if entry is None:
            raise FileNotFoundError(self._rel)
        return _read_entry(_site_mv, entry)

    def read_text(self, encoding="utf-8", errors="strict") -> str:
        return self.read_bytes().decode(encoding, errors)

    def __str__(self) -> str:
        return self._disk_path()

    def __repr__(self) -> str:
        return f"_ZipTraversable({self._rel!r})"


class _ResourceReader:
    """TraversableResources provider for packages archived in translocal-site.zip."""

    def __init__(self, rel_dir: str):
        self._rel_dir = rel_dir

    def files(self):
        return _ZipTraversable(self._rel_dir)


class _BundleLoader(SourceFileLoader):
    """Serves hot bytecode from translocal-code.bin and source/resources from zip."""

    def __init__(self, fullname, path, rel_dir=None):
        super().__init__(fullname, path)
        self._rel_dir = rel_dir

    def get_code(self, fullname):
        entry = _index.get(fullname)
        if entry is None or os.path.join(sys.prefix, entry[0]) != self.path:
            return super().get_code(fullname)
        code = marshal.loads(_data[entry[2]:entry[2] + entry[3]])
        _imp._fix_co_filename(code, self.path)  # what SourceFileLoader does for bytecode
        return code

    def get_data(self, path):
        if os.path.isfile(path):
            return super().get_data(path)
        raw = _lookup_zip_bytes(path)
        if raw is not None:
            return raw
        raise FileNotFoundError(path)

    def path_stats(self, path):
        if os.path.isfile(path):
            return super().path_stats(path)
        raw = _lookup_zip_bytes(path)
        if raw is not None:
            return {"mtime": 0, "size": len(raw)}
        raise FileNotFoundError(path)

    def get_resource_reader(self, fullname):
        if self._rel_dir is not None:
            return _ResourceReader(self._rel_dir)
        return None


class _ZipSourceLoader(SourceFileLoader):
    """Compiles cold modules from translocal-site.zip in memory without writing .pyc."""

    def __init__(self, fullname, path, zip_rel, rel_dir=None):
        super().__init__(fullname, path)
        self._zip_rel = zip_rel
        self._rel_dir = rel_dir

    def get_code(self, fullname):
        entry = _site_files.get(self._zip_rel)
        if entry is None:
            return super().get_code(fullname)
        raw = _read_entry(_site_mv, entry)
        return compile(raw, self.path, "exec", dont_inherit=True)

    def get_data(self, path):
        if os.path.isfile(path):
            return super().get_data(path)
        raw = _lookup_zip_bytes(path)
        if raw is not None:
            return raw
        raise FileNotFoundError(path)

    def path_stats(self, path):
        if os.path.isfile(path):
            return super().path_stats(path)
        raw = _lookup_zip_bytes(path)
        if raw is not None:
            return {"mtime": 0, "size": len(raw)}
        raise FileNotFoundError(path)

    def get_resource_reader(self, fullname):
        if self._rel_dir is not None:
            return _ResourceReader(self._rel_dir)
        return None


def _rel_dir_for_origin(rel_from_prefix: str, is_pkg: bool):
    if not is_pkg:
        return None
    norm = rel_from_prefix.replace("\\", "/")
    prefix = "Lib/site-packages/"
    if norm.startswith(prefix):
        sub = norm[len(prefix):]
        if "/" in sub:
            return sub.rsplit("/", 1)[0]
    return None


def _stdlib_search_locations(rel_from_prefix: str, origin: str):
    """Include python312.zip/<pkg> for stdlib packages so cold stdlib submodules resolve."""
    locs = [os.path.dirname(origin)]
    if _stdlib_mv is not None:
        norm = rel_from_prefix.replace("\\", "/")
        if norm.startswith("Lib/") and not norm.startswith("Lib/site-packages/"):
            sub = norm[4:]
            if "/" in sub:
                pkg_rel = sub.rsplit("/", 1)[0]
                locs.insert(0, os.path.join(STDLIB_ZIP_PATH, pkg_rel.replace("/", os.sep)))
    return locs


def _find_in_site_paths(name: str, search_paths):
    """Locate a module or package inside translocal-site.zip relative to search_paths.

    Handles packages that append vendored subdirectories (e.g. setuptools/_vendor)
    to sys.path as well as nested submodule imports under those vendored packages.
    """
    if not _site_files:
        return None
    tail = name.rsplit(".", 1)[-1]
    site_prefix = _SITE_DIR_NORM + os.sep
    for raw_dir in search_paths:
        if not isinstance(raw_dir, str) or not raw_dir:
            continue
        ap = os.path.abspath(raw_dir)
        ap_norm = os.path.normcase(ap)
        if ap_norm == _SITE_DIR_NORM:
            base_rel = ""
        elif ap_norm.startswith(site_prefix):
            base_rel = ap[len(_SITE_DIR) + 1:].replace("\\", "/").rstrip("/")
        else:
            continue

        prefix = f"{base_rel}/" if base_rel else ""
        pkg_init = f"{prefix}{tail}/__init__.py"
        if pkg_init in _site_files:
            origin = os.path.join(_SITE_DIR, pkg_init.replace("/", os.sep))
            rel_dir = f"{prefix}{tail}"
            return spec_from_file_location(
                name, origin, loader=_ZipSourceLoader(name, origin, pkg_init, rel_dir),
                submodule_search_locations=[os.path.dirname(origin)],
            )
        mod_file = f"{prefix}{tail}.py"
        if mod_file in _site_files:
            origin = os.path.join(_SITE_DIR, mod_file.replace("/", os.sep))
            return spec_from_file_location(
                name, origin, loader=_ZipSourceLoader(name, origin, mod_file, None),
            )
        ns_dir = f"{prefix}{tail}"
        if ns_dir in _site_children:
            spec = ModuleSpec(name, loader=None, is_package=True)
            spec.submodule_search_locations = [os.path.join(_SITE_DIR, ns_dir.replace("/", os.sep))]
            return spec
    return None


class _Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        entry = _index.get(name)
        if entry is not None:
            origin = os.path.join(sys.prefix, entry[0])
            rel_dir = _rel_dir_for_origin(entry[0], entry[1])
            locs = _stdlib_search_locations(entry[0], origin) if entry[1] else None
            return spec_from_file_location(
                name, origin, loader=_BundleLoader(name, origin, rel_dir),
                submodule_search_locations=locs,
            )

        zentry = _site_modules.get(name)
        if zentry is not None:
            rel, is_pkg = zentry
            origin = os.path.join(_SITE_DIR, rel.replace("/", os.sep))
            rel_dir = rel.rsplit("/", 1)[0] if is_pkg and "/" in rel else None
            return spec_from_file_location(
                name, origin, loader=_ZipSourceLoader(name, origin, rel, rel_dir),
                submodule_search_locations=[os.path.dirname(origin)] if is_pkg else None,
            )

        ns_dir = _site_ns.get(name)
        if ns_dir is not None:
            spec = ModuleSpec(name, loader=None, is_package=True)
            spec.submodule_search_locations = [os.path.join(_SITE_DIR, ns_dir.replace("/", os.sep))]
            return spec

        if _site_files:
            return _find_in_site_paths(name, path if path is not None else sys.path)

        return None

    @staticmethod
    def invalidate_caches():
        pass


def _build_site_index(files):
    """Index Python modules, namespace packages and directory tree from site zip."""
    modules = {}
    children_sets = {"": set()}
    all_dirs = set()

    for rel in files:
        parts = rel.split("/")
        parent = ""
        for part in parts[:-1]:
            children_sets.setdefault(parent, set()).add(part)
            parent = f"{parent}/{part}" if parent else part
            all_dirs.add(parent)
            children_sets.setdefault(parent, set())
        children_sets.setdefault(parent, set()).add(parts[-1])

        if not rel.endswith(".py"):
            continue
        if any(p.endswith(".dist-info") or "." in p for p in parts[:-1]):
            continue
        stem = parts[-1][:-3]
        if stem == "__init__":
            if not parts[:-1]:
                continue
            mod_name = ".".join(parts[:-1])
            modules[mod_name] = (rel, True)
        else:
            if "." in stem:
                continue
            mod_name = ".".join((*parts[:-1], stem))
            if mod_name not in modules:
                modules[mod_name] = (rel, False)

    ns = {}
    for d in all_dirs:
        parts = d.split("/")
        if any(not p.isidentifier() for p in parts):
            continue
        mod_name = ".".join(parts)
        if mod_name not in modules:
            ns[mod_name] = d

    children = {k: tuple(sorted(v)) for k, v in children_sets.items()}
    return modules, ns, children


def build_zip_index(runtime_dir=None):
    """Precompute translocal-site.idx for a compacted runtime so startup skips zip parsing."""
    root = os.path.abspath(runtime_dir or sys.prefix)
    site_zip = os.path.join(root, "translocal-site.zip")
    stdlib_zip = os.path.join(
        root, f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    )
    site_mv = _mmap_readonly(site_zip)
    site_files = _index_zip(site_zip, site_mv) if site_mv is not None else {}
    site_modules, site_ns, site_children = _build_site_index(site_files) if site_files else ({}, {}, {})
    stdlib_mv = _mmap_readonly(stdlib_zip)
    stdlib_files = _index_zip(stdlib_zip, stdlib_mv) if stdlib_mv is not None else {}
    payload = marshal.dumps((site_files, site_modules, site_ns, site_children, stdlib_files))
    idx_path = os.path.join(root, "translocal-site.idx")
    with open(idx_path + ".tmp", "wb") as f:
        f.write(_IDX_HEADER + payload)
    os.replace(idx_path + ".tmp", idx_path)
    return len(site_files), len(stdlib_files)


def _load_prebuilt_index():
    try:
        with open(SITE_IDX_PATH, "rb") as f:
            raw = f.read()
    except OSError:
        return None
    if not raw.startswith(_IDX_HEADER):
        return None
    try:
        return marshal.loads(raw[len(_IDX_HEADER):])
    except (ValueError, EOFError, TypeError):
        return None


_orig_sfl_get_data = SourceFileLoader.get_data
_orig_sfl_path_stats = SourceFileLoader.path_stats
_orig_sfl_set_data = SourceFileLoader.set_data


def _patched_sfl_get_data(self, path):
    if os.path.isfile(path):
        return _orig_sfl_get_data(self, path)
    raw = _lookup_zip_bytes(path)
    if raw is not None:
        return raw
    return _orig_sfl_get_data(self, path)


def _patched_sfl_path_stats(self, path):
    if os.path.isfile(path):
        return _orig_sfl_path_stats(self, path)
    raw = _lookup_zip_bytes(path)
    if raw is not None:
        return {"mtime": 0, "size": len(raw)}
    return _orig_sfl_path_stats(self, path)


def _patched_sfl_set_data(self, path, data, *, _mode=0o666):
    # Do not recreate __pycache__ trees on disk for modules archived in the zip.
    if not os.path.isfile(self.path) and _lookup_zip_bytes(self.path) is not None:
        return
    return _orig_sfl_set_data(self, path, data, _mode=_mode)


def install():
    global _installed, _data, _index
    global _site_mv, _site_files, _site_modules, _site_ns, _site_children
    global _stdlib_mv, _stdlib_files

    if _installed:
        return
    _installed = True

    # 1. Load precompiled hot bytecode bundle if present.
    try:
        with open(PATH, "rb") as f:
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        data = None
    if data is not None:
        if data[:len(_HEADER)] == _HEADER:
            start = len(_HEADER) + 8
            end = start + int.from_bytes(data[len(_HEADER):start], "little")
            _index, _data = marshal.loads(data[start:end]), memoryview(data)[end:]
        else:
            data.close()

    # 2. Map archived site-packages and stdlib zips (using prebuilt marshal index if present).
    has_site_zip = os.path.isfile(SITE_ZIP_PATH)
    has_stdlib_zip = os.path.isfile(STDLIB_ZIP_PATH)
    if has_site_zip or has_stdlib_zip:
        if has_site_zip:
            _site_mv = _mmap_readonly(SITE_ZIP_PATH)
        if has_stdlib_zip:
            _stdlib_mv = _mmap_readonly(STDLIB_ZIP_PATH)

        prebuilt = _load_prebuilt_index()
        if prebuilt is not None:
            _site_files, _site_modules, _site_ns, _site_children, _stdlib_files = prebuilt
        else:
            if _site_mv is not None:
                _site_files = _index_zip(SITE_ZIP_PATH, _site_mv)
                if _site_files:
                    _site_modules, _site_ns, _site_children = _build_site_index(_site_files)
            if _stdlib_mv is not None:
                _stdlib_files = _index_zip(STDLIB_ZIP_PATH, _stdlib_mv)

        if _site_files and SITE_ZIP_PATH not in sys.path:
            # Append so importlib.metadata discovers .dist-info in the zip while
            # on-disk extensions in Lib/site-packages keep priority.
            sys.path.append(SITE_ZIP_PATH)

    if _site_files or _stdlib_files:
        # Support third-party code that bypasses sys.meta_path via spec_from_file_location().
        SourceFileLoader.get_data = _patched_sfl_get_data
        SourceFileLoader.path_stats = _patched_sfl_path_stats
        SourceFileLoader.set_data = _patched_sfl_set_data

    if _index or _site_modules:
        try:
            idx = sys.meta_path.index(PathFinder)
        except ValueError:
            idx = len(sys.meta_path)
        sys.meta_path.insert(idx, _Finder)


def build(names):
    """Write the bundle for the named modules, compiled from their source."""
    index, chunks, offset = {}, [], 0
    for name in sorted(names):
        spec = sys.modules[name].__spec__
        rel = os.path.relpath(spec.origin, sys.prefix)
        with open(spec.origin, "rb") as f:
            code = compile(f.read(), rel, "exec", dont_inherit=True)
        chunk = marshal.dumps(code)
        index[name] = (rel, spec.submodule_search_locations is not None, offset, len(chunk))
        chunks.append(chunk)
        offset += len(chunk)
    head = marshal.dumps(index)
    with open(PATH + ".tmp", "wb") as f:
        f.write(_HEADER + len(head).to_bytes(8, "little") + head)
        f.writelines(chunks)
    os.replace(PATH + ".tmp", PATH)
    return index
