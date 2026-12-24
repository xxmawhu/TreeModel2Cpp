"""Layout helpers for the layer-deduplicated SoA generator.

DESIGN BACKGROUND:
    ``SoaDedupGenerator`` expands variable-depth trees to a shared maximum
    depth and needs leaf values replicated by the missing fan-out.  Keeping
    this pure-data step in a helper keeps the C++ emission class focused and
    within the single-file line limit.

DESIGN RATIONALE:
    The helper operates only on ``DSTreeData`` and returns a plain list of
    floats; it emits no C++ text and performs no I/O.

EVIDENCE:
    CatBoost 500 trees depth=6 and LightGBM 437 trees depth=15 (rejected by
    the depth guardrail in the caller) use the same expansion rule.

DEPENDENCIES:
    ``core.ds_tree.DSTreeData``.
"""

from __future__ import annotations

from ..core.ds_tree import DSTreeData


def flatten_leaf_values(ds_trees: list[DSTreeData], max_depth: int) -> list[float]:
    """Expand each tree's leaf values to ``1 << max_depth`` entries."""
    out: list[float] = []
    for ds in ds_trees:
        if ds.max_depth < max_depth:
            fan = 1 << (max_depth - ds.max_depth)
            for value in ds.leaf_values:
                out.extend([value] * fan)
        else:
            out.extend(ds.leaf_values)
    return out


__all__ = ["flatten_leaf_values"]
