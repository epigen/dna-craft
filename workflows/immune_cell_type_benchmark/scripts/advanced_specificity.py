"""Re-export of the repo-root `advanced_specificity`.

Re-exporting instead of copying means there is exactly one implementation.
"""

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "_advanced_specificity_impl", Path(_REPO_ROOT) / "advanced_specificity.py")
_impl = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_impl)

AdvancedSpecificity = _impl.AdvancedSpecificity
LOGSUMEXP = _impl.LOGSUMEXP

__all__ = ["AdvancedSpecificity", "LOGSUMEXP"]
