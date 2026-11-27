"""PRProducer runtime: AssetCollector, EditPlanner, PREditor and ToolExecutor glue.

Importing the package puts the repository root and `toolkit/` on `sys.path`,
which the flat toolkit modules (renderer, tool-call codecs, prompt builders) rely on.
"""
import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'toolkit'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
