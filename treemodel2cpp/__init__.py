"""Top-level alias package for treemodel2cpp.

DESIGN BACKGROUND:
    PyPI distribution name is ``treemodel2cpp`` while historical public import
    path is ``bdt2cpp``. Users installing the distribution expect to import the
    distribution name as well.

DESIGN RATIONALE:
    Re-export the public API and metadata from ``bdt2cpp`` instead of duplicating
    implementation, keeping a single source of truth for API behavior.

EVIDENCE:
    Existing callers in source project use ``import bdt2cpp``; distribution name
    ``bdt2cpp`` is already occupied on PyPI by an unrelated package, requiring a
    new distribution name with backward-compatible import path.
"""

from __future__ import annotations

from bdt2cpp import *  # noqa: F403
from bdt2cpp import (
    SUPPORTED_FLOAT_TYPES,
    SUPPORTED_METHODS,
    __all__,
    __version__,
)

# ``__all__`` imported from bdt2cpp is a list; keep alias metadata explicit.
__all__ = list(__all__) + ["SUPPORTED_METHODS", "SUPPORTED_FLOAT_TYPES", "__version__"]
