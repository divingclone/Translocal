"""Serve the service's Python modules from one file.

The API server and the engine each import over 5,000 modules. Opening their
bytecode files one by one costs Windows over two seconds per process, most of
it in file opens and stats. The runtime build compiles those modules into
runtime/translocal-code.bin, and _translocal.pth installs a finder that maps
it into every Python process of the runtime. Modules keep their real
__file__, __path__ and source files; only their bytecode comes from the
bundle. Anything not in it imports normally.

The build and `buildruntime -update` regenerate the bundle from source, like
the bytecode it replaces.
"""
import _imp
import marshal
import mmap
import os
import sys
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import MAGIC_NUMBER, spec_from_file_location

PATH = os.path.join(sys.prefix, "translocal-code.bin")
_HEADER = b"TLCODE1\0" + MAGIC_NUMBER
_index = {}  # module name -> (path relative to sys.prefix, is package, offset, size)
_data = None


class _Loader(SourceFileLoader):
    def get_code(self, fullname):
        entry = _index.get(fullname)
        if entry is None or os.path.join(sys.prefix, entry[0]) != self.path:
            return super().get_code(fullname)
        code = marshal.loads(_data[entry[2]:entry[2] + entry[3]])
        _imp._fix_co_filename(code, self.path)  # what SourceFileLoader does for bytecode
        return code


class _Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        entry = _index.get(name)
        if entry is None:
            return None
        origin = os.path.join(sys.prefix, entry[0])
        return spec_from_file_location(
            name, origin, loader=_Loader(name, origin),
            submodule_search_locations=[os.path.dirname(origin)] if entry[1] else None)

    @staticmethod
    def invalidate_caches():
        pass


def install():
    global _data, _index
    if _data is not None:
        return
    try:
        with open(PATH, "rb") as f:
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        return  # no bundle: a fresh build, or an old runtime
    if data[:len(_HEADER)] != _HEADER:  # built for another Python
        data.close()
        return
    start = len(_HEADER) + 8
    end = start + int.from_bytes(data[len(_HEADER):start], "little")
    _index, _data = marshal.loads(data[start:end]), memoryview(data)[end:]
    sys.meta_path.insert(sys.meta_path.index(PathFinder), _Finder)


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
