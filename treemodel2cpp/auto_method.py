"""Auto method selection for tree model inference.

This module implements automatic selection of the optimal inference method
based on model characteristics (max_depth, n_trees, n_features).

Decision logic (based on benchmark results):
- soa achieves 2x+ over original SOA for depth=3-6, n_trees>=500
- branch_free is competitive for small models (n_trees<100)
- For depth>=3 and n_trees>=500: soa is optimal

Usage:
    >>> import treemodel2cpp
    >>> method = treemodel2cpp.select_method(model)
    >>> treemodel2cpp.gen_header(model, save_path="model.hpp", method=method)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger

from .core.parser import ModelParser

if TYPE_CHECKING:
    pass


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


def select_method(model: Any) -> str:
    """Select the optimal inference method for a given model.

    Decision logic based on benchmark results (AMD EPYC Zen3):

    | Depth | n_trees | Best method | Reason |
    |-------|---------|-------------|--------|
    | >=3   | >=500   | soa         | 2x+ over branch_free, cache-friendly |
    | else  | any     | branch_free | SIMD overhead dominates for small models |

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost.

    Returns:
        Method name string: "soa" or "branch_free".

    Raises:
        TypeError: If model is None or unsupported type.
    """
    max_depth, n_trees = get_model_stats(model)

    logger.info(f"Model stats: max_depth={max_depth}, n_trees={n_trees}")

    if max_depth >= 3 and n_trees >= 500:
        logger.info("Selecting soa (depth>=3, n_trees>=500)")
        return "soa"

    logger.info("Selecting branch_free (default for small/shallow models)")
    return "branch_free"


def get_compile_hints(method: str) -> list[str]:
    """Get recommended compiler flags for a method.

    Args:
        method: Method name string.

    Returns:
        List of recommended compiler flags.
    """
    if method == "soa":
        # soa needs -Ofast for best SIMD performance
        return ["-Ofast", "-march=native", "-mavx2"]

    if method == "branch_free":
        # branch_free benefits from -Os (smaller code, better I-cache)
        return ["-Os", "-march=native"]

    # Default
    return ["-O3", "-march=native"]


__all__ = ["get_model_stats", "select_method", "get_compile_hints"]
