"""Feature-affinity regrouping for oblivious SIMD tree groups.

DESIGN BACKGROUND:
    E1 experiments (2026-12-24) showed that CatBoost 500 trees depth=6
    benefit from pre-broadcast feature vectors plus static blend masks.
    The blend instruction count of an 8-tree group depends on the number of
    distinct features at each depth; trees are independent in a sum so their
    order can be changed without changing the model.

DESIGN RATIONALE:
    Greedy grouping fills each 8-tree bucket around a seed tree and chooses
    the remaining candidate that adds the fewest new distinct features across
    all depths.  This is deterministic (counter-style tie breaking keeps the
    earliest remaining tree) and runs per uniform-depth group in O(n^2 * k)
    simple set lookups for n trees of depth k.  Reordering trees changes
    float32 summation order only, within the same tolerance as other
    SIMD grouping changes.

EVIDENCE:
    CatBoost 500 trees depth=6 (372 layers): original blend histogram
    d={1:27,2:54,3:73,4:58,5:48,6:44,7:38,8:30} (1224 blend ops) became
    regroup d={1:131,2:80,3:74,4:43,5:36,6:7,7:1} (542 blend ops);
    p50/p99 improved from 1.622/10.780 to 1.202/6.572 ns/tree, max_abs_err
    3.992e-06.  Universality is evaluated in
    docs/OPTIMIZATION_HISTORY_AND_LIMITS.md.

DEPENDENCIES:
    Standard library collections.abc and typing only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def affinity_regroup(
    items: Sequence[T],
    key: Callable[[T], Sequence[int]],
    *,
    group_size: int = 8,
) -> list[T]:
    """Reorder items so nearby SIMD lanes share features at each depth.

    Args:
        items: Input sequence; order is treated as the starting order.
        key: Function returning per-depth feature ids for an item.
        group_size: SIMD lane count (default 8 for AVX2 float lanes).

    Returns:
        New list with the same items reordered into greedy affinity groups.
        Ties preserve the earliest remaining item in ``items``.

    Raises:
        ValueError: If ``group_size`` is not positive.

    Termination:
        Outer loop invariant: ``remaining`` shrinks by at least one item per
        iteration (the seed ``first`` is popped and never re-added), so
        ``len(remaining)`` is a strictly decreasing variant bounded below by
        zero.  Inner loop invariant: each iteration pops one candidate and
        appends it to ``group`` when ``remaining`` is non-empty, so
        ``group_size - len(group)`` is a strictly decreasing variant bounded
        below by zero.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    remaining = list(items)
    ordered: list[T] = []
    while remaining:
        first = remaining.pop(0)
        group = [first]
        first_feats = key(first)
        used: list[set[int]] = [{feat} for feat in first_feats]
        while len(group) < group_size and remaining:
            best_i = 0
            best_score: int | None = None
            for i, cand in enumerate(remaining):
                feats = key(cand)
                score = 0
                for d, feat in enumerate(feats):
                    if d >= len(used):
                        used.append(set())
                    if feat not in used[d]:
                        score += 1
                if best_score is None or score < best_score:
                    best_score = score
                    best_i = i
            cand = remaining.pop(best_i)
            group.append(cand)
            for d, feat in enumerate(key(cand)):
                if d >= len(used):
                    used.append(set())
                used[d].add(feat)
        ordered.extend(group)
    return ordered


def blend_operations(
    feature_ids_per_tree: Sequence[Sequence[int]],
    *,
    group_size: int = 8,
) -> int:
    """Count expected ``vblendvps`` operations for full SIMD groups.

    Each full group of ``group_size`` trees needs ``d - 1`` blend operations
    per depth where ``d`` is the number of distinct features at that depth.
    Tail trees (``len % group_size``) use scalar code and are excluded.

    Args:
        feature_ids_per_tree: Per-tree feature id sequence in generated order.
        group_size: SIMD lane count (default 8 for AVX2 float lanes).

    Returns:
        Expected number of blend instructions for all full groups.
    """
    ops = 0
    n_full = len(feature_ids_per_tree) // group_size
    for g in range(n_full):
        group = feature_ids_per_tree[g * group_size : (g + 1) * group_size]
        depth = len(group[0]) if group else 0
        for d in range(depth):
            distinct = {feats[d] for feats in group}
            ops += max(len(distinct) - 1, 0)
    return ops


__all__ = ["affinity_regroup", "blend_operations"]
