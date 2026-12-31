"""Auto method selection for tree model inference.

DESIGN BACKGROUND:
    Auto selection now follows computable criteria from Notion review
    (2026-12-24): oblivious LUT tree count/size via k histogram and cumulative
    bytes, per-tree mixed representation for broad k ranges, AVX2 feature
    detection, and SoA depth/fill-rate/memory guardrails.

DESIGN RATIONALE:
    Selection is a pure function of parsed tree statistics and explicit
    budgets.  Oblivious candidates are ranked by the cumulative curve
    sum(2^k_t * 4 bytes) starting at k<=12 (16 KiB/tree) and lowered until the
    total fits the 256 KiB memory budget.  A forest that is entirely LUT trees
    uses ``oblivious_simd`` only when all trees share one k (the generator pads
    every tree to the maximum k, so mixed k would allocate
    ``n_trees * 2^max_k * 4`` bytes); otherwise it uses per-k groups
    (``oblivious_hybrid``) without padding.  Remaining trees use traversal code.

EVIDENCE:
    Independent inputs:
    - CatBoost 500 trees depth=6: all k=6 -> uniform LUT 128,000 B;
      padded SIMD equals LUT, so oblivious_simd passes the budget gate.
    - XGBoost 500 trees max_depth=6: k 1..12, LUT sum(2^k*4)=121,648 B;
      padded SIMD would need 8,192,000 B > budget, so static selection uses
      oblivious_hybrid (per-k groups, no padding).
    - LightGBM 437 trees (num_leaves 31/63/127): k 1..32, k<=12 selects
      310 trees (66,576 B), rest traversal -> oblivious_hybrid; SoA rejected
      by depth 15 > 12, fill 0.00028 < 0.5, est bytes > budget.

Usage:
    >>> import treemodel2cpp
    >>> method = treemodel2cpp.select_method(model)
    >>> treemodel2cpp.gen_header(model, save_path="model.hpp", method=method)

DEPENDENCIES:
    loguru, project ``core.auto_plan`` and ``core.parser``.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

import numpy as np
from loguru import logger

from .core.auto_bench import measure_auto_plan
from .core.auto_plan import (
    AutoPlan,
    default_memory_budget_bytes,
    detect_avx2,
    detect_avx512,
    plan_auto_from_trees,
    resolve_target_isa,
)
from .core.model_utils import ModelType
from .core.parser import ModelParser
from .core.tree import missing_routing_method_ok, missing_routing_rejection_message


def get_model_stats(model: Any) -> tuple[int, int]:
    """Get model statistics: (max_depth, n_trees).

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost.

    Returns:
        Tuple of (max_depth, n_trees).
        max_depth: Maximum tree depth across all trees in the forest.
        n_trees: Number of trees in the model.

    Raises:
        TypeError: If model is None or unsupported type.
    """
    if model is None:
        raise TypeError("model cannot be None")

    parser = ModelParser()
    trees = parser.parse(model)

    if not trees:
        raise ValueError("No trees found in model")

    n_trees = len(trees)

    # Compute max_depth across all trees
    max_depth = 0
    for tree in trees:
        tree_depth = tree._compute_max_depth()
        if tree_depth > max_depth:
            max_depth = tree_depth

    return max_depth, n_trees


def _apply_target_isa(
    target_isa: str | None,
    supports_avx2: bool | None,
    supports_avx512: bool | None,
) -> tuple[bool | None, bool | None]:
    """Translate a high-level ``target_isa`` into support booleans."""
    if target_isa is None:
        return supports_avx2, supports_avx512
    if supports_avx2 is not None or supports_avx512 is not None:
        raise ValueError(
            "target_isa cannot be combined with supports_avx2/"
            "supports_avx512; pass either the ISA name or explicit flags"
        )
    resolved = resolve_target_isa(target_isa)
    return resolved != "scalar", resolved == "avx512"


def _resolve_auto_plan(
    model: Any,
    *,
    float_type: str,
    memory_budget_bytes: int | None,
    supports_avx2: bool | None,
    supports_avx512: bool | None,
    measure: bool,
) -> AutoPlan:
    parser = ModelParser()
    trees = parser.parse(model)
    if not trees:
        raise ValueError("No trees found in model")
    plan = plan_auto_from_trees(
        trees,
        float_type=float_type,
        memory_budget_bytes=memory_budget_bytes,
        supports_avx2=supports_avx2,
        supports_avx512=supports_avx512,
    )
    if not measure:
        return _apply_missing_routing_fallback(plan, trees)
    use_strict_lt = parser.model_type == ModelType.XGBOOST
    base_score = float(getattr(parser, "base_score", 0.0) or 0.0)
    digest = hashlib.blake2b(digest_size=16)
    for tree in trees:
        digest.update(np.asarray(tree.split_feature, dtype=np.int64).tobytes())
        digest.update(np.asarray(tree.threshold, dtype=np.float64).tobytes())
        digest.update(np.asarray(tree.left_child, dtype=np.int64).tobytes())
        digest.update(np.asarray(tree.right_child, dtype=np.int64).tobytes())
        digest.update(np.asarray(tree.leaf_value, dtype=np.float64).tobytes())
    model_key = (
        digest.hexdigest(),
        plan.n_trees,
        plan.max_depth,
        tuple(plan.k_histogram.items()),
        round(plan.fill_rate, 9),
        plan.lut_memory_bytes,
        plan.estimated_soa_bytes,
        round(base_score, 9),
        use_strict_lt,
        plan.supports_avx512,
        plan.simd_isa,
    )
    method, timings = measure_auto_plan(
        plan,
        trees,
        model_key=model_key,
        base_score=base_score,
        use_strict_lt=use_strict_lt,
    )
    if method != plan.method:
        plan = replace(
            plan,
            method=method,
            reason=(
                f"{plan.reason}; build-time benchmark chose {method} "
                f"from {sorted(timings.items(), key=lambda kv: kv[1])}"
            ),
        )
    return _apply_missing_routing_fallback(plan, trees)


def _apply_missing_routing_fallback(plan: AutoPlan, trees: list[Any]) -> AutoPlan:
    """Force branch_free when the chosen method cannot honour NaN routing."""
    if missing_routing_method_ok(trees, plan.method):
        return plan
    return replace(
        plan,
        method="branch_free",
        reason=(
            f"{plan.reason}; model has NaN missing-value routing, "
            f"{missing_routing_rejection_message(trees, plan.method)}"
        ),
    )


def analyze_auto_selection(
    model: Any,
    *,
    float_type: str = "float",
    memory_budget_bytes: int | None = None,
    supports_avx2: bool | None = None,
    supports_avx512: bool | None = None,
    target_isa: str | None = None,
    measure: bool = True,
) -> AutoPlan:
    """Return full auto-selection plan including k histogram and cumulative bytes.

    When ``measure`` is True (default), feasible candidates are timed with a
    build-time microbenchmark on the target machine and the fastest method is
    written into ``plan.method``; the static guardrails still determine the
    candidate set and ``k_cap``/LUT fields.

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost.
        float_type: "float" or "double"; double disables AVX2 SIMD LUT.
        memory_budget_bytes: Read-only/LUT byte budget; defaults to 256 KiB.
        supports_avx2: Override AVX2 detection when provided.
        supports_avx512: Enable 16-lane AVX-512 generation and AVX-512
            compile flags (explicit opt-in; auto leaves 16-lane off).
        target_isa: Simple ISA budget ("auto", "avx2", "avx512", "scalar");
            cannot be combined with supports_avx2/supports_avx512.
        measure: Run build-time microbenchmark among feasible candidates.
    """
    if model is None:
        raise TypeError("model cannot be None")
    supports_avx2, supports_avx512 = _apply_target_isa(
        target_isa, supports_avx2, supports_avx512
    )
    return _resolve_auto_plan(
        model,
        float_type=float_type,
        memory_budget_bytes=memory_budget_bytes,
        supports_avx2=supports_avx2,
        supports_avx512=supports_avx512,
        measure=measure,
    )


def select_method(
    model: Any,
    *,
    float_type: str = "float",
    memory_budget_bytes: int | None = None,
    supports_avx2: bool | None = None,
    supports_avx512: bool | None = None,
    target_isa: str | None = None,
    measure: bool = True,
) -> str:
    """Select the optimal inference method for a given model.

    Decision order:
    1. Static guardrails build the feasible candidate set:
       - Oblivious LUT criteria: per-tree k <= 20, cumulative
         sum(2^k_t * float_bytes) within memory budget, k_cap lowered from
         12 until the curve fits; uniform-k forest -> oblivious_simd/scalar,
         mixed-k forest -> oblivious_hybrid per-k groups (oblivious_simd only
         when padded bytes fit the budget), subset -> oblivious_hybrid.
       - SoA guardrails: max_depth <= 12; for max_depth <= 8 the fill-rate
         lower bound is exempt and padded leaf table bytes <= memory budget
         apply, while deeper models keep fill_rate >= 0.5 and estimated
         read-only bytes within memory budget.
       - Dedup eligibility: d1_share >= 0.5 or (fill_rate >= 0.5 and
         symmetry_score >= 0.8), plus max_depth <= 12, float32, AVX2 and
         estimated dedup bytes within budget -> soa_dedup candidates.
       - branch_free is always a candidate.
    2. When more than one candidate exists and ``measure`` is True (default),
       compile each candidate header with the production generator and time
       it on the target machine (3 repetitions median), selecting the fastest.
       Feasible candidates include oblivious_hybrid_blend (AVX2),
       oblivious_simd_blend_regroup / oblivious_hybrid_blend_regroup (AVX2)
       and soa_dedup/soa_dedup_blend when the dedup eligibility gate passes.
    3. Otherwise branch_free.

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost.
        float_type: "float" or "double"; double disables AVX2 SIMD LUT.
        memory_budget_bytes: Override memory budget for selection.
        supports_avx2: Override AVX2 detection (deterministic tests).
        supports_avx512: Enable 16-lane AVX-512 generation (explicit opt-in).
        target_isa: Simple ISA budget ("auto", "avx2", "avx512", "scalar");
            cannot be combined with supports_avx2/supports_avx512.
        measure: Run build-time microbenchmark among feasible candidates.

    Returns:
        Method name string: "oblivious_simd", "oblivious_scalar",
        "oblivious_hybrid", "oblivious_hybrid_blend",
        "oblivious_simd_blend_regroup", "oblivious_hybrid_blend_regroup",
        "soa", "soa_dedup", "soa_dedup_blend", or "branch_free".

    Raises:
        TypeError: If model is None or unsupported type.
    """
    if model is None:
        raise TypeError("model cannot be None")
    supports_avx2, supports_avx512 = _apply_target_isa(
        target_isa, supports_avx2, supports_avx512
    )
    plan = _resolve_auto_plan(
        model,
        float_type=float_type,
        memory_budget_bytes=memory_budget_bytes,
        supports_avx2=supports_avx2,
        supports_avx512=supports_avx512,
        measure=measure,
    )
    logger.info(
        "Model stats: max_depth={}, n_trees={}, k_histogram={}, "
        "fill_rate={:.6f}, lut_bytes={}, budget={}, avx2={}, avx512={}, "
        "simd={}, simd_isa={}",
        plan.max_depth,
        plan.n_trees,
        plan.k_histogram,
        plan.fill_rate,
        plan.lut_memory_bytes,
        plan.memory_budget_bytes,
        plan.supports_avx2,
        plan.supports_avx512,
        plan.simd_enabled,
        plan.simd_isa,
    )
    logger.info("Selecting {}: {}", plan.method, plan.reason)
    return plan.method


def get_compile_hints(method: str, *, simd_isa: str = "avx2") -> list[str]:
    """Get recommended compiler flags for a method.

    Args:
        method: Method name string.
        simd_isa: Target vector ISA ("avx2" or "avx512").

    Returns:
        List of recommended compiler flags.
    """
    if method in ("soa", "soa_dedup", "soa_dedup_blend"):
        if simd_isa == "avx512":
            return ["-Ofast", "-march=native", "-mavx512f", "-mavx512vl"]
        return ["-Ofast", "-march=native", "-mavx2"]
    if method == "branch_free":
        return ["-Os", "-march=native"]
    if method in (
        "oblivious_simd",
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_simd_blend_regroup",
        "oblivious_hybrid_blend_regroup",
        "cross_sample_simd",
    ):
        if simd_isa == "avx512":
            return ["-O3", "-march=native", "-mavx512f", "-mavx512vl"]
        return ["-O3", "-march=native", "-mavx2"]
    if method == "oblivious_scalar":
        return ["-O3", "-march=native"]
    return ["-O3", "-march=native"]


__all__ = [
    "AutoPlan",
    "analyze_auto_selection",
    "default_memory_budget_bytes",
    "detect_avx2",
    "detect_avx512",
    "get_compile_hints",
    "get_model_stats",
    "plan_auto_from_trees",
    "select_method",
]
