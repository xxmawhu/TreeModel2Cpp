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
    - CatBoost 500 trees depth=6: k histogram {6: 500}, 128,000 B LUT;
      dedup stats d1_share=1.0, symmetry_score=1.0, est dedup 143,000 B.
    - XGBoost max_depth=6 500 trees: k in 1..12, 121,648 B LUT; padded SIMD
      would need 8,192,000 B so mixed-k selects oblivious_hybrid; dedup
      eligible via d1_share=0.635.
    - LightGBM 437 trees (num_leaves 31/63/127): k in 1..32, k<=12 gives
      310 trees / 66,576 B; remaining trees use traversal.
    - Depth-6 review (2026-12-25): XGBoost fill=0.3635 and LightGBM
      fill=0.2785 were rejected by the fill-rate guardrail even though the
      padded leaf table is only 500 * 2^6 * 4 = 128,000 B <= 262,144 B,
      causing 1.56x/2.66x regret vs explicit soa. For max_depth <= 8 the
      fill-rate lower bound is therefore exempt and the read-only guard is
      applied to the padded leaf table; deeper models retain fill>=0.5 and
      estimated_soa_bytes <= budget.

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
    dedup_eligible: bool = False
    d1_share: float = 0.0
    symmetry_score: float = 0.0
    padded_simd_lut_bytes: int = 0
    estimated_dedup_bytes: int = 0
    supports_avx512: bool = False
    simd_isa: str = "avx2"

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


SUPPORTED_TARGET_ISAS = ("auto", "avx2", "avx512", "scalar")


def resolve_target_isa(target_isa: str) -> str:
    """Resolve a target ISA configuration to a concrete ISA string.

    ALGORITHM: Validate against ``auto``, ``avx2``, ``avx512`` and ``scalar``;
      ``auto`` probes AVX2 from /proc/cpuinfo, else scalar.
    RATIONALE: Public code-generation APIs take one simple ISA parameter and
      map it to AVX2/AVX-512 support booleans and generator lane width.
      ``auto`` resolves to AVX2 (8-lane) even on AVX-512 hosts because the
      AWS Ice Lake benchmark showed the 16-lane generator slower than 8-lane
      for every tested model (e.g. CatBoost blend_regroup 1.142 vs 0.988
      ns/tree); ``-march=native`` still lets the compiler lower 256-bit blends
      to EVEX ``vblendmps``.  ``avx512`` remains an explicit opt-in.
    EDGE CASES: Non-string input raises TypeError; unknown names raise
      ValueError with supported choices.

    Args:
        target_isa: Target ISA budget.

    Returns:
        Concrete ISA: "avx512", "avx2", or "scalar".
    """
    if target_isa is None:
        raise TypeError(
            f"target_isa cannot be None. Supported ISAs: {SUPPORTED_TARGET_ISAS}"
        )
    if not isinstance(target_isa, str):
        raise TypeError(
            f"target_isa must be a string, got {type(target_isa).__name__}. "
            f"Supported ISAs: {SUPPORTED_TARGET_ISAS}"
        )
    if target_isa not in SUPPORTED_TARGET_ISAS:
        raise ValueError(
            f"Invalid target_isa: '{target_isa}'. "
            f"Supported ISAs: {SUPPORTED_TARGET_ISAS}\n"
            "  - 'auto': detect AVX2 from /proc/cpuinfo (8-lane AVX2 generator "
            "with -march=native)\n"
            "  - 'avx2': 8-lane AVX2 intrinsics (-mavx2)\n"
            "  - 'avx512': 16-lane AVX-512F intrinsics "
            "(-mavx512f -mavx512vl, explicit opt-in)\n"
            "  - 'scalar': disable SIMD LUT paths"
        )
    if target_isa == "auto":
        return "avx2" if detect_avx2() else "scalar"
    return target_isa


def _detect_cpu_flags(required: tuple[str, ...]) -> bool:
    """Return True when /proc/cpuinfo lists every flag in ``required``."""
    text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            return all(flag in flags for flag in required)
    return False


def detect_avx2() -> bool:
    """Detect AVX2 support from /proc/cpuinfo.

    Returns:
        True when the first processor flags list contains ``avx2``.

    Raises:
        OSError: If /proc/cpuinfo cannot be read (fail-closed on Linux).
    """
    return _detect_cpu_flags(("avx2",))


def detect_avx512() -> bool:
    """Detect AVX-512F + AVX-512VL support from /proc/cpuinfo.

    The 16-lane generator uses AVX-512F mask instructions and production
    compile flags add ``-mavx512f -mavx512vl``; AVX2 blend compilation also
    uses AVX-512VL for EVEX ``vblendmps`` lowering.  Requiring both flags
    matches the actual ISA budget, so AVX-512F-only CPUs fall back to AVX2.

    Returns:
        True when the first processor flags list contains both ``avx512f``
        and ``avx512vl``.

    Raises:
        OSError: If /proc/cpuinfo cannot be read (fail-closed on Linux).
    """
    return _detect_cpu_flags(("avx512f", "avx512vl"))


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


def _layer_condition_stats(trees: list[Any]) -> tuple[float, float]:
    """Compute layer dedup statistics matching the DS-tree generators.

    For each tree and each layer d below the tree's max depth, the generator
    considers all 2^d heap positions; missing children are padded with the
    default split condition (feature 0, threshold 0.5).  Returns
    ``(d1_share, symmetry_score)`` where ``d1_share`` is the fraction of
    tree-layers with a single distinct condition and ``symmetry_score`` is the
    mean of ``1 / d_i`` over tree-layers.
    """
    total_layers = 0
    d1_layers = 0
    sym_sum = 0.0
    for tree in trees:
        max_depth = int(tree._compute_max_depth())
        if max_depth <= 0:
            continue
        layer_conds: list[list[tuple[int, float]]] = [[] for _ in range(max_depth)]
        layer_counts = [0] * max_depth

        def walk(node_id: int, depth: int) -> None:
            if node_id < 0 or depth >= max_depth:
                return
            layer_conds[depth].append(
                (int(tree.split_feature[node_id]), float(tree.threshold[node_id]))
            )
            layer_counts[depth] += 1
            walk(int(tree.left_child[node_id]), depth + 1)
            walk(int(tree.right_child[node_id]), depth + 1)

        walk(0, 0)
        for d in range(max_depth):
            conds = set(layer_conds[d])
            if layer_counts[d] < (1 << d):
                conds.add((0, 0.5))
            di = len(conds) if conds else 1
            total_layers += 1
            if di == 1:
                d1_layers += 1
            sym_sum += 1.0 / di
    if total_layers == 0:
        return 0.0, 0.0
    return d1_layers / total_layers, sym_sum / total_layers


def _soa_guardrails_ok(
    *,
    n_trees: int,
    max_depth: int,
    float_bytes: int,
    fill_rate: float,
    estimated_soa_bytes: int,
    memory_budget_bytes: int,
    soa_min_fill_rate: float = DEFAULT_SOA_MIN_FILL_RATE,
    soa_max_depth: int = DEFAULT_SOA_MAX_DEPTH,
) -> bool:
    """Return whether the SoA guardrails admit this forest.

    DESIGN: Depth cap applies to every model. For shallow forests
    (max_depth <= 8) the fill-rate lower bound is exempt and the read-only
    guard compares the padded leaf table (n_trees * 2^max_depth *
    float_bytes) against the same memory budget used by dedup; deeper
    forests keep fill_rate >= soa_min_fill_rate and estimated_soa_bytes <=
    memory_budget_bytes. Rationale: at depth 6 the padded leaf table is
    128,000 B for 500 trees (<= 262,144 B) while the fill-rate floor only
    blocked the fastest method and caused 1.56x/2.66x regret.
    """
    if max_depth > soa_max_depth:
        return False
    if max_depth <= 8:
        padded_leaf_bytes = n_trees * (1 << max_depth) * float_bytes
        return padded_leaf_bytes <= memory_budget_bytes
    return fill_rate >= soa_min_fill_rate and estimated_soa_bytes <= memory_budget_bytes


def soa_guardrails_ok(
    plan: AutoPlan,
    *,
    soa_min_fill_rate: float = DEFAULT_SOA_MIN_FILL_RATE,
    soa_max_depth: int = DEFAULT_SOA_MAX_DEPTH,
) -> bool:
    """Public AutoPlan adapter for :func:`_soa_guardrails_ok`."""
    return _soa_guardrails_ok(
        n_trees=plan.n_trees,
        max_depth=plan.max_depth,
        float_bytes=plan.float_bytes,
        fill_rate=plan.fill_rate,
        estimated_soa_bytes=plan.estimated_soa_bytes,
        memory_budget_bytes=plan.memory_budget_bytes,
        soa_min_fill_rate=soa_min_fill_rate,
        soa_max_depth=soa_max_depth,
    )


def _estimate_dedup_bytes(trees: list[Any], max_depth: int, float_bytes: int) -> int:
    """Estimate read-only bytes of the layer-dedup SoA generator.

    Mirrors ``SoaDedupGenerator`` layout: padded leaf table plus either
    broadcast condition arrays (all trees single-condition at depth d) or
    per-tree deduplicated condition tables indexed by ``cid``.  Used as a
    memory-budget gate for auto candidates.
    """
    n_trees = len(trees)
    max_feat = 0
    for tree in trees:
        for fi in tree.split_feature:
            if int(fi) > max_feat:
                max_feat = int(fi)
    fi_bytes = 1 if max_feat <= 255 else (2 if max_feat <= 65535 else 4)
    total = n_trees * (1 << max_depth) * float_bytes
    for d in range(max_depth):
        npt = 1 << d
        node_base = npt - 1
        uniq_counts: list[int] = []
        max_c = 1
        for tree in trees:
            conds: list[tuple[int, float]] = []
            for off in range(npt):
                ni = node_base + off
                if ni < len(tree.split_feature):
                    conds.append(
                        (int(tree.split_feature[ni]), float(tree.threshold[ni]))
                    )
                else:
                    conds.append((0, 0.0))
            di = len(set(conds))
            uniq_counts.append(di)
            max_c = max(max_c, di)
        if all(di == 1 for di in uniq_counts):
            total += n_trees * (fi_bytes + 4)
        else:
            cid_bytes = 1 if max_c <= 256 else 2
            cond_count = sum(uniq_counts)
            total += (
                cond_count * (fi_bytes + 4)
                + (n_trees + 1) * 4
                + n_trees * npt * cid_bytes
            )
    return total


def plan_auto_from_trees(
    trees: list[Any],
    *,
    float_type: str = "float",
    memory_budget_bytes: int | None = None,
    supports_avx2: bool | None = None,
    supports_avx512: bool | None = None,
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
    candidates; float_type != float disables SIMD LUT.

    Args:
        trees: Parsed TreeData list.
        float_type: "float" or "double".
        memory_budget_bytes: Override budget in bytes.
        supports_avx2: Override AVX2 detection for deterministic tests.
        supports_avx512: Enable 16-lane AVX-512 generation (explicit opt-in;
            auto leaves 16-lane off because 8-lane measured faster on Ice Lake).
        max_k: Maximum k eligible for LUT conversion.
        k_cap_max: Starting per-tree LUT depth cap.
        soa_max_depth: SoA depth limit.
        soa_min_fill_rate: SoA fill-rate threshold.

    Returns:
        AutoPlan with histogram, cumulative curve and chosen method.

    Raises:
        ValueError: If trees is empty, float_type is invalid, or AVX-512 is
            enabled while AVX2 is explicitly disabled.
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
    # Auto never selects the 16-lane generator: AWS Ice Lake measurements show
    # 8-lane AVX2 is faster for every tested model, while -march=native still
    # enables EVEX lowering.  Explicit supports_avx512=True opts into 16-lane.
    avx512 = False if supports_avx512 is None else supports_avx512
    if avx512 and supports_avx2 is False:
        raise ValueError(
            "supports_avx512=True is incompatible with supports_avx2=False"
        )
    if avx512:
        avx2 = True
    simd_enabled = avx2 and float_type == "float"
    simd_isa = "avx512" if avx512 and float_type == "float" else "avx2"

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
    selected_ks = {k_values[i] for i in lut_indices}
    d1_share, symmetry_score = _layer_condition_stats(trees)
    # E3 criterion: at least half of tree-layers are single-condition
    # (d_i == 1), OR the forest is dense and symmetric enough for layer
    # deduplication to broadcast most layers.
    dedup_eligible = d1_share >= 0.5 or (
        fill_rate >= soa_min_fill_rate and symmetry_score >= 0.8
    )
    max_hist_k = max(k_values) if k_values else 0
    padded_simd_lut_bytes = (
        n_trees * (1 << max_hist_k) * float_bytes if max_hist_k > 0 else 0
    )
    est_dedup = _estimate_dedup_bytes(trees, max_depth, float_bytes)

    if lut_indices:
        if not traversal_indices and len(selected_ks) <= 1:
            method = "oblivious_simd" if simd_enabled else "oblivious_scalar"
            reason = (
                f"all {n_trees} trees k<= {k_cap} (uniform k={next(iter(selected_ks), 0)}), "
                f"LUT {lut_bytes} B <= budget {budget} B, "
                f"avx2={avx2}, avx512={avx512}, simd={simd_enabled}"
            )
        elif not traversal_indices:
            # Mixing k values in one ObliviousSimdGenerator forest pads every
            # tree to max k (actual LUT = n_trees * 2^max_k * float_bytes).
            # Use per-k LUT groups instead: no padding, LUT bytes stay sum(2^k).
            method = "oblivious_hybrid"
            reason = (
                f"all {n_trees} trees k<= {k_cap} but mixed k="
                f"{sorted(selected_ks)}: per-k LUT groups without padding "
                f"({lut_bytes} B <= budget {budget} B; padded SIMD would need "
                f"{padded_simd_lut_bytes} B), avx2={avx2}, "
                f"avx512={avx512}, simd={simd_enabled}"
            )
        else:
            method = "oblivious_hybrid"
            reason = (
                f"{len(lut_indices)} LUT trees k<= {k_cap} ({lut_bytes} B <= "
                f"budget {budget} B), {len(traversal_indices)} traversal trees, "
                f"avx2={avx2}, avx512={avx512}, simd={simd_enabled}"
            )
    elif simd_enabled and _soa_guardrails_ok(
        n_trees=n_trees,
        max_depth=max_depth,
        float_bytes=float_bytes,
        fill_rate=fill_rate,
        estimated_soa_bytes=est_soa,
        memory_budget_bytes=budget,
        soa_min_fill_rate=soa_min_fill_rate,
        soa_max_depth=soa_max_depth,
    ):
        # SoaNoPadGenerator emits AVX2 float intrinsics unconditionally, so
        # SoA requires both AVX2 and float32 (same constraint as explicit soa).
        method = "soa"
        if max_depth <= 8:
            padded_leaf_bytes = n_trees * (1 << max_depth) * float_bytes
            reason = (
                f"soa guardrails pass: depth {max_depth}<= {soa_max_depth}, "
                f"shallow depth<=8 exempts fill floor, padded leaf "
                f"{padded_leaf_bytes} B <= budget {budget} B"
            )
        else:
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
        dedup_eligible=dedup_eligible,
        d1_share=d1_share,
        symmetry_score=symmetry_score,
        padded_simd_lut_bytes=padded_simd_lut_bytes,
        estimated_dedup_bytes=est_dedup,
        supports_avx512=avx512,
        simd_isa=simd_isa,
    )


def plan_auto_from_model(
    model: Any,
    *,
    float_type: str = "float",
    memory_budget_bytes: int | None = None,
    supports_avx2: bool | None = None,
    supports_avx512: bool | None = None,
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
        supports_avx512: Enable 16-lane AVX-512 generation (explicit opt-in).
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
        supports_avx512=supports_avx512,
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
    "SUPPORTED_TARGET_ISAS",
    "default_memory_budget_bytes",
    "detect_avx2",
    "detect_avx512",
    "plan_auto_from_model",
    "plan_auto_from_trees",
    "resolve_target_isa",
    "soa_guardrails_ok",
]
