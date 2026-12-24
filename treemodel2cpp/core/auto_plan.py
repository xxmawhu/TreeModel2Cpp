"""Auto method selection planning for tree model inference.

DESIGN BACKGROUND:
    `select_method` previously used only max_depth and n_trees thresholds.
    Notion review requested computable criteria for including oblivious
    methods in `auto`, a per-tree mixed representation for forests whose k
    values span a wide range, and guardrails for SoA padding and read-only
    memory size.

DESIGN RATIONALE:
    All decisions are deterministic functions of model statistics plus
    explicit budget/cap constants.  LUT size per tree is 2^k entries of
    `float_bytes` bytes (4 for float32, matching the requested sum(2^k_t * 4)
    curve), so the cumulative curve over k can be scanned from the
    L1-friendly cap (k=12, 16 KiB per tree in float32) downward until the
    total fits the target memory budget (default 256 KiB, half of a 512 KiB
    L2).  Trees above the resulting cap use traversal code in the mixed
    generator.  AVX2 availability is detected from `/proc/cpuinfo`; the SIMD
    generator is float32-only because it uses AVX2 32-bit gathers, so
    `double` falls back to scalar LUT lookup.

EVIDENCE:
    Measured real models (breast_cancer, 2026-12-24):
    - CatBoost 500 trees depth=6: k histogram {6: 500}, 128,000 B LUT.
    - XGBoost max_depth=6 500 trees: k in 1..12, 121,648 B LUT.
    - LightGBM 437 trees (num_leaves 31/63/127): k in 1..32, k<=12 gives
      310 trees / 66,576 B; remaining trees use traversal.

DEPENDENCIES:
    Standard library only; ModelParser is imported lazily in
    `plan_auto_from_model`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_OBLIVIOUS_K = 20
DEFAULT_K_CAP = 12  # 2^12 * 4 B = 16 KiB per tree, fits half of a 32 KiB L1d
DEFAULT_SOA_MAX_DEPTH = 12
DEFAULT_SOA_MIN_FILL_RATE = 0.5
FLOAT_BYTES = 4
DOUBLE_BYTES = 8
DEFAULT_MEMORY_BUDGET_BYTES = 256 * 1024


@dataclass(frozen=True)
class AutoPlan:
    """Result of deterministic auto method planning.

    DESIGN: Immutable snapshot of model statistics, cumulative LUT curve and
    chosen method so callers can audit selection without re-parsing.
    THREAD SAFETY: Frozen dataclass with immutable tuples; nested dicts are
    read-only by convention.
    PERFORMANCE: O(n_trees * cumulative_limit) planning only.
    EXAMPLE:
        >>> plan = analyze_auto_selection(model)
        >>> plan.k_histogram, plan.k_cumulative[12], plan.method
    """

    method: str
    n_trees: int
    max_depth: int
    float_type: str
    float_bytes: int
    k_values: tuple[int, ...]
    k_histogram: dict[int, int]
    k_cumulative: dict[int, tuple[int, int]]
    k_cap: int
    lut_tree_indices: tuple[int, ...]
    traversal_tree_indices: tuple[int, ...]
    lut_memory_bytes: int
    fill_rate: float
    estimated_soa_bytes: int
    supports_avx2: bool
    simd_enabled: bool
    memory_budget_bytes: int
    reason: str

    def cumulative_lut_bytes(self, cap: int) -> tuple[int, int]:
        """Return (tree_count, bytes) for trees with 1 <= k <= cap."""
        if cap in self.k_cumulative:
            return self.k_cumulative[cap]
        selected = [k for k in self.k_values if 1 <= k <= cap]
        return len(selected), sum((1 << k) * self.float_bytes for k in selected)


def _float_bytes(float_type: str) -> int:
    if float_type == "float":
        return FLOAT_BYTES
    if float_type == "double":
        return DOUBLE_BYTES
    raise ValueError(
        f"Invalid float_type: '{float_type}'. Expected 'float' or 'double'"
    )


def detect_avx2() -> bool:
    """Detect AVX2 support from /proc/cpuinfo.

    Returns:
        True when the first processor flags list contains ``avx2``.

    Raises:
        OSError: If /proc/cpuinfo cannot be read (fail-closed on Linux).
    """
    text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        if line.startswith("flags"):
            flags = line.split(":", 1)[1].split()
            return "avx2" in flags
    return False


def default_memory_budget_bytes() -> int:
    """Return the deterministic default LUT/read-only memory budget (256 KiB)."""
    return DEFAULT_MEMORY_BUDGET_BYTES


def _estimate_soa_bytes(trees: list[Any], max_depth: int, float_bytes: int) -> int:
    n_trees = len(trees)
    max_feat = 0
    for tree in trees:
        for fi in tree.split_feature:
            if int(fi) > max_feat:
                max_feat = int(fi)
    if max_feat <= 255:
        fi_bytes = 1
    elif max_feat <= 65535:
        fi_bytes = 2
    else:
        fi_bytes = 4
    nodes_per_tree = (1 << max_depth) - 1
    leaves_per_tree = 1 << max_depth
    total_nodes = n_trees * nodes_per_tree
    total_leaves = n_trees * leaves_per_tree
    return (
        total_nodes * fi_bytes + total_nodes * float_bytes + total_leaves * float_bytes
    )


def plan_auto_from_trees(
    trees: list[Any],
    *,
    float_type: str = "float",
    memory_budget_bytes: int | None = None,
    supports_avx2: bool | None = None,
    max_k: int = MAX_OBLIVIOUS_K,
    k_cap_max: int = DEFAULT_K_CAP,
    soa_max_depth: int = DEFAULT_SOA_MAX_DEPTH,
    soa_min_fill_rate: float = DEFAULT_SOA_MIN_FILL_RATE,
) -> AutoPlan:
    """Compute an auto-selection plan from parsed trees.

    ALGORITHM: Compute per-tree k and fill rate, build cumulative LUT bytes,
    scan k_cap from min(k_cap_max, max_k) down to 1 for a non-empty selected
    set within budget, then apply SoA guardrails or branch_free fallback.
    RATIONALE: Budget and cap are explicit constants; selection is reproducible.
    EDGE CASES: No trees raises ValueError; k=0 or k>max_k trees are traversal
    candidates; float_type != float disables AVX2 SIMD LUT.

    Args:
        trees: Parsed TreeData list.
        float_type: "float" or "double".
        memory_budget_bytes: Override budget in bytes.
        supports_avx2: Override AVX2 detection for deterministic tests.
        max_k: Maximum k eligible for LUT conversion.
        k_cap_max: Starting per-tree LUT depth cap.
        soa_max_depth: SoA depth limit.
        soa_min_fill_rate: SoA fill-rate threshold.

    Returns:
        AutoPlan with histogram, cumulative curve and chosen method.

    Raises:
        ValueError: If trees is empty or float_type is invalid.
    """
    if not trees:
        raise ValueError("No trees found in model")

    float_bytes = _float_bytes(float_type)
    n_trees = len(trees)
    depths = [tree._compute_max_depth() for tree in trees]
    max_depth = max(depths)
    k_values = tuple(tree.get_oblivious_k() for tree in trees)
    histogram = dict(sorted(Counter(k_values).items()))

    max_hist_k = max(k_values) if k_values else 0
    cumulative_limit = max(max_k, max_hist_k)
    cumulative: dict[int, tuple[int, int]] = {0: (0, 0)}
    for cap in range(1, cumulative_limit + 1):
        cap_ks = [k for k in k_values if 1 <= k <= cap]
        cumulative[cap] = (
            len(cap_ks),
            sum((1 << k) * float_bytes for k in cap_ks),
        )

    total_leaves = sum(tree.num_leaves for tree in trees)
    denominator = n_trees * (1 << max_depth)
    fill_rate = total_leaves / denominator if denominator else 0.0
    est_soa = _estimate_soa_bytes(trees, max_depth, float_bytes)

    budget = (
        default_memory_budget_bytes()
        if memory_budget_bytes is None
        else memory_budget_bytes
    )
    avx2 = detect_avx2() if supports_avx2 is None else supports_avx2
    simd_enabled = avx2 and float_type == "float"

    cap_limit = min(k_cap_max, max_k)
    k_cap = 0
    lut_indices: tuple[int, ...] = ()
    lut_bytes = 0
    for cap in range(cap_limit, 0, -1):
        lut_selected = tuple(
            i for i, k in enumerate(k_values) if 1 <= k <= min(cap, max_k)
        )
        if not lut_selected:
            continue
        candidate_bytes = sum((1 << k_values[i]) * float_bytes for i in lut_selected)
        if candidate_bytes <= budget:
            k_cap = cap
            lut_indices = lut_selected
            lut_bytes = candidate_bytes
            break

    traversal_indices = tuple(i for i in range(n_trees) if i not in set(lut_indices))

    if lut_indices:
        if not traversal_indices:
            method = "oblivious_simd" if simd_enabled else "oblivious_scalar"
            reason = (
                f"all {n_trees} trees k<= {k_cap}, LUT {lut_bytes} B <= "
                f"budget {budget} B, avx2={avx2}, simd={simd_enabled}"
            )
        else:
            method = "oblivious_hybrid"
            reason = (
                f"{len(lut_indices)} LUT trees k<= {k_cap} ({lut_bytes} B <= "
                f"budget {budget} B), {len(traversal_indices)} traversal trees, "
                f"avx2={avx2}, simd={simd_enabled}"
            )
    elif (
        max_depth <= soa_max_depth
        and fill_rate >= soa_min_fill_rate
        and est_soa <= budget
    ):
        method = "soa"
        reason = (
            f"soa guardrails pass: depth {max_depth}<= {soa_max_depth}, "
            f"fill {fill_rate:.4f}>= {soa_min_fill_rate}, est {est_soa} B <= "
            f"budget {budget} B"
        )
    else:
        method = "branch_free"
        reason = (
            f"fallback branch_free: depth {max_depth}, fill {fill_rate:.4f}, "
            f"est soa {est_soa} B, budget {budget} B, no LUT trees"
        )

    return AutoPlan(
        method=method,
        n_trees=n_trees,
        max_depth=max_depth,
        float_type=float_type,
        float_bytes=float_bytes,
        k_values=k_values,
        k_histogram=histogram,
        k_cumulative=cumulative,
        k_cap=k_cap,
        lut_tree_indices=lut_indices,
        traversal_tree_indices=traversal_indices,
        lut_memory_bytes=lut_bytes,
        fill_rate=fill_rate,
        estimated_soa_bytes=est_soa,
        supports_avx2=avx2,
        simd_enabled=simd_enabled,
        memory_budget_bytes=budget,
        reason=reason,
    )


def plan_auto_from_model(
    model: Any,
    *,
    float_type: str = "float",
    memory_budget_bytes: int | None = None,
    supports_avx2: bool | None = None,
    max_k: int = MAX_OBLIVIOUS_K,
    k_cap_max: int = DEFAULT_K_CAP,
    soa_max_depth: int = DEFAULT_SOA_MAX_DEPTH,
    soa_min_fill_rate: float = DEFAULT_SOA_MIN_FILL_RATE,
) -> AutoPlan:
    """Parse a model and compute its auto-selection plan.

    Args:
        model: Trained LightGBM, XGBoost or CatBoost model.
        float_type: "float" or "double".
        memory_budget_bytes: Override budget in bytes.
        supports_avx2: Override AVX2 detection.
        max_k: Maximum k eligible for LUT conversion.
        k_cap_max: Starting per-tree LUT depth cap.
        soa_max_depth: SoA depth limit.
        soa_min_fill_rate: SoA fill-rate threshold.

    Returns:
        AutoPlan for the parsed forest.

    Raises:
        ValueError: If the model has no trees or float_type is invalid.
    """
    from .parser import ModelParser

    parser = ModelParser()
    trees = parser.parse(model)
    return plan_auto_from_trees(
        trees,
        float_type=float_type,
        memory_budget_bytes=memory_budget_bytes,
        supports_avx2=supports_avx2,
        max_k=max_k,
        k_cap_max=k_cap_max,
        soa_max_depth=soa_max_depth,
        soa_min_fill_rate=soa_min_fill_rate,
    )


__all__ = [
    "AutoPlan",
    "DEFAULT_K_CAP",
    "DEFAULT_MEMORY_BUDGET_BYTES",
    "DEFAULT_SOA_MAX_DEPTH",
    "DEFAULT_SOA_MIN_FILL_RATE",
    "MAX_OBLIVIOUS_K",
    "default_memory_budget_bytes",
    "detect_avx2",
    "plan_auto_from_model",
    "plan_auto_from_trees",
]
