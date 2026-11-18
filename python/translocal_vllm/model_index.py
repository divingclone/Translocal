"""Release-built export index for Transformers' bundled models."""
import json
import os
from pathlib import Path
import sys


_models = Path(sys.prefix, "Lib", "site-packages", "transformers", "models")
_roots = {os.path.normcase(str(path)) for path in (_models, _models / "__init__.py")}
_index = _models / ".translocal-exports.json"


def load(module_path):
    if os.path.normcase(os.fspath(module_path)) not in _roots:
        return None
    from transformers import __version__

    try:
        with _index.open(encoding="utf8") as f:
            index = json.load(f)
        if index["transformers"] == __version__:
            # Transformers augments the top-level map. Give each caller its
            # own sets, as its normal directory scan does.
            return {frozenset(backends): {name: set(symbols) for name, symbols in modules.items()}
                    for backends, modules in index["exports"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def build():
    from transformers import __version__
    from transformers.utils.import_utils import create_import_structure_from_path, spread_import_structure

    # Always use the upstream scanner, even when refreshing a previous build.
    structure = spread_import_structure(create_import_structure_from_path(_models))
    exports = sorted((sorted(key), {name: sorted(symbols) for name, symbols in modules.items()})
                     for key, modules in structure.items())
    _index.write_text(json.dumps({"transformers": __version__, "exports": exports},
                                 separators=(",", ":"), sort_keys=True), encoding="utf8")
    if load(_models) != structure:
        raise ValueError("bundled Transformers exports differ from the source scan")
