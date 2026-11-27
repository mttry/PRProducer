import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (ROOT, ROOT / 'toolkit', ROOT / 'prproducer', ROOT / 'asset_library', ROOT / 'semantic_case_annotation',
          ROOT / 'data_pipeline' / 'prproj_reader', HERE / 'prproducer', HERE / 'toolkit', HERE / 'asset_library'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import importlib.util as _util

# Tests that need the training stack (torch / transformers / ms-swift) are skipped
# when it is not installed; install requirements-train.txt to run them.
_HEAVY = ('torch', 'transformers', 'swift')
collect_ignore = []
if any(_util.find_spec(m) is None for m in _HEAVY):
    for _t in HERE.rglob('test_*.py'):
        _src = _t.read_text(errors='ignore')
        if any(f'import {m}' in _src or f'from {m}' in _src for m in _HEAVY) or any(
                name in _src for name in ('compact_v2_ms_swift_runtime', 'check_ms_swift_compact_v2',
                                          'evaluate_qwen35_validation60')):
            collect_ignore.append(str(_t.relative_to(HERE)))

import pytest as _pytest

_SKIP_FILE = HERE / 'environment_skips.txt'


def _environment_skips():
    if not _SKIP_FILE.exists():
        return {}
    out = {}
    for line in _SKIP_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        path, _, reason = line.partition(':')
        out[path.strip().removeprefix('tests/')] = reason.strip()
    return out


def pytest_collection_modifyitems(config, items):
    skips = _environment_skips()
    for item in items:
        try:
            rel = item.path.resolve().relative_to(HERE).as_posix()
        except ValueError:
            continue
        if rel in skips:
            item.add_marker(_pytest.mark.skip(reason=skips[rel]))
