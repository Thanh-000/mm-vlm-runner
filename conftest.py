"""Root pytest conftest: evict any foreign site-packages/tests module pre-imported on Colab before collecting tests/."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_LOCAL_TESTS_DIR = _REPO_ROOT / "tests"
_LOADED = sys.modules.get("tests")
if _LOADED is not None:
    _loaded_file = getattr(_LOADED, "__file__", None)
    if not _loaded_file or Path(_loaded_file).resolve().parent != _LOCAL_TESTS_DIR:
        for _name in [k for k in sys.modules if k == "tests" or k.startswith("tests.")]:
            sys.modules.pop(_name, None)
if str(_REPO_ROOT) not in sys.path or sys.path.index(str(_REPO_ROOT)) > 0:
    sys.path[:] = [str(_REPO_ROOT), *[p for p in sys.path if p != str(_REPO_ROOT)]]
