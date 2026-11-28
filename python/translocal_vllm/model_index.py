"""Release-built export and package-distribution index for Transformers."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys


_models = Path(sys.prefix, "Lib", "site-packages", "transformers", "models")
_roots = {os.path.normcase(str(path)) for path in (_models, _models / "__init__.py")}
_index = _models / ".translocal-exports.json"
_cached = None


def _read_index():
    global _cached
    if _cached is not None:
        return _cached
    from transformers import __version__

    try:
        with _index.open(encoding="utf8") as f:
            index = json.load(f)
        if index["transformers"] == __version__:
            _cached = index
            return index
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def load(module_path):
    if os.path.normcase(os.fspath(module_path)) not in _roots:
        return None
    index = _read_index()
    if index is None:
        return None
    try:
        # Transformers augments the top-level map. Give each caller its
        # own sets, as its normal directory scan does.
        return {frozenset(backends): {name: set(symbols) for name, symbols in modules.items()}
                for backends, modules in index["exports"]}
    except (KeyError, TypeError, AttributeError):
        return None


def load_packages():
    """Return cached importlib.metadata.packages_distributions() for this runtime."""
    index = _read_index()
    if index is None:
        return None
    pkgs = index.get("packages")
    if not isinstance(pkgs, dict):
        return None
    return {name: list(dists) for name, dists in pkgs.items()}


def build():
    global _cached
    from transformers import __version__
    from transformers.utils.import_utils import create_import_structure_from_path, spread_import_structure

    # Always use the upstream scanners, even when refreshing a previous build.
    structure = spread_import_structure(create_import_structure_from_path(_models))
    exports = sorted((sorted(key), {name: sorted(symbols) for name, symbols in modules.items()})
                     for key, modules in structure.items())
    packages = {name: list(dists) for name, dists in sorted(importlib.metadata.packages_distributions().items())}
    _index.write_text(
        json.dumps({"transformers": __version__, "exports": exports, "packages": packages},
                   separators=(",", ":"), sort_keys=True),
        encoding="utf8",
    )
    _cached = None
    if load(_models) != structure:
        raise ValueError("bundled Transformers exports differ from the source scan")
    if load_packages() != packages:
        raise ValueError("bundled package distributions differ from importlib.metadata")
