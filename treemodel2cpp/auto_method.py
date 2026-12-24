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
    total fits the 256 KiB memory budget.  Remaining trees use traversal code.

EVIDENCE:
    Independent inputs:
    - CatBoost 500 trees depth=6: all k=6 -> oblivious_simd (128,000 B).
    - XGBoost 500 trees max_depth=6: k 1..12 -> oblivious_simd (121,648 B).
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

from typing import Any

from loguru import logger

from .core.auto_plan import (
    AutoPlan,
    default_memory_budget_bytes,
    detect_avx2,
    plan_auto_from_model,
    plan_auto_from_trees,
)
from .core.parser import ModelParser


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


def analyze_auto_selection(
    model: Any,
    *,
    float_type: str = "float",
    memory_budget_bytes: int | None = None,
    supports_avx2: bool | None = None,
) -> AutoPlan:
    """Return full auto-selection plan including k histogram and cumulative bytes.

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost.
        float_type: "float" or "double"; double disables AVX2 SIMD LUT.
        memory_budget_bytes: Read-only/LUT byte budget; defaults to 256 KiB.
        supports_avx2: Override AVX2 detection when provided.
    """
    if model is None:
        raise TypeError("model cannot be None")
    return plan_auto_from_model(
        model,
        float_type=float_type,
        memory_budget_bytes=memory_budget_bytes,
        supports_avx2=supports_avx2,
    )


def select_method(
    model: Any,
    *,
    float_type: str = "float",
    memory_budget_bytes: int | None = None,
    supports_avx2: bool | None = None,
) -> str:
    """Select the optimal inference method for a given model.

    Decision order:
    1. Oblivious LUT criteria: per-tree k <= 20, cumulative
       sum(2^k_t * float_bytes) within memory budget (default half of detected
       L2, 256 KiB fallback), k_cap chosen by lowering from 12 until the
       cumulative curve fits.
       - All trees fit: oblivious_simd when AVX2 is available and float32,
         else oblivious_scalar.
       - Subset fits: oblivious_hybrid (LUT groups + branch_free traversal).
    2. SoA guardrails: max_depth <= 12, fill_rate >= 0.5, estimated read-only
       bytes within memory budget.
    3. Otherwise branch_free.

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost.
        float_type: "float" or "double"; double disables AVX2 SIMD LUT.
        memory_budget_bytes: Override memory budget for selection.
        supports_avx2: Override AVX2 detection (deterministic tests).

    Returns:
        Method name string: "oblivious_simd", "oblivious_scalar",
        "oblivious_hybrid", "soa", or "branch_free".

    Raises:
        TypeError: If model is None or unsupported type.
    """
    if model is None:
        raise TypeError("model cannot be None")
    plan = plan_auto_from_model(
        model,
        float_type=float_type,
        memory_budget_bytes=memory_budget_bytes,
        supports_avx2=supports_avx2,
    )
    logger.info(
        "Model stats: max_depth={}, n_trees={}, k_histogram={}, "
        "fill_rate={:.6f}, lut_bytes={}, budget={}, avx2={}, simd={}",
        plan.max_depth,
        plan.n_trees,
        plan.k_histogram,
        plan.fill_rate,
        plan.lut_memory_bytes,
        plan.memory_budget_bytes,
        plan.supports_avx2,
        plan.simd_enabled,
    )
    logger.info("Selecting {}: {}", plan.method, plan.reason)
    return plan.method


def get_compile_hints(method: str) -> list[str]:
    """Get recommended compiler flags for a method.

    Args:
        method: Method name string.

    Returns:
        List of recommended compiler flags.
    """
    if method == "soa":
        return ["-Ofast", "-march=native", "-mavx2"]
    if method == "branch_free":
        return ["-Os", "-march=native"]
    if method in ("oblivious_simd", "oblivious_hybrid"):
        return ["-O3", "-march=native", "-mavx2"]
    if method == "oblivious_scalar":
        return ["-O3", "-march=native"]
    return ["-O3", "-march=native"]


__all__ = [
    "AutoPlan",
    "analyze_auto_selection",
    "default_memory_budget_bytes",
    "detect_avx2",
    "get_compile_hints",
    "get_model_stats",
    "plan_auto_from_trees",
    "select_method",
]
