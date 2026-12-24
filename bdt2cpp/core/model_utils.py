"""
Model type detection and feature count utilities.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    pass


class ModelType(Enum):
    """Supported tree model types."""

    LIGHTGBM = "lightgbm"
    XGBOOST = "xgboost"
    CATBOOST = "catboost"


def detect_model_type(model: Any) -> ModelType:
    """Detect the type of a trained tree model.

    Args:
        model: A trained model from LightGBM, XGBoost, or CatBoost.

    Returns:
        ModelType enum value.

    Raises:
        ValueError: If model type is not supported.
    """
    model_type = type(model).__name__
    module = type(model).__module__

    if "lightgbm" in module and model_type == "Booster":
        return ModelType.LIGHTGBM

    if "xgboost" in module and model_type == "Booster":
        return ModelType.XGBOOST

    if "catboost" in module and model_type in (
        "CatBoost",
        "CatBoostRegressor",
        "CatBoostClassifier",
    ):
        return ModelType.CATBOOST

    logger.error(f"Unsupported model type: {module}.{model_type}")
    raise ValueError(
        f"Unsupported model type: {module}.{model_type}. "
        "Expected lightgbm.Booster, xgboost.Booster, or catboost.CatBoost."
    )


def get_n_features(model: Any) -> int:
    """Get the number of input features from a trained tree model.

    Args:
        model: A trained model from LightGBM, XGBoost, or CatBoost.

    Returns:
        Number of features.

    Raises:
        ValueError: If model type is not supported.
    """
    detected = detect_model_type(model)

    if detected == ModelType.LIGHTGBM:
        return model.num_feature()

    if detected == ModelType.XGBOOST:
        return _xgboost_n_features(model)

    return model.n_features_in_


def _xgboost_n_features(booster: Any) -> int:
    """Get number of features from XGBoost Booster.

    Strategy:
        1. Try ``booster.num_features()`` (XGBoost >= 1.0)
        2. Fallback: scan ``get_dump()`` text for max feature index (>= 0.72)
    """
    try:
        return booster.num_features()
    except (AttributeError, TypeError):
        logger.debug("booster.num_features() not available, inferring from get_dump()")

    import re

    max_feat = -1
    pattern = re.compile(r"f(\d+)<")
    for tree_dump in booster.get_dump():
        for m in pattern.finditer(tree_dump):
            feat_id = int(m.group(1))
            if feat_id > max_feat:
                max_feat = feat_id

    if max_feat < 0:
        raise ValueError(
            "Cannot determine number of features from XGBoost model. "
            "No splits found in model dump."
        )

    n_features = max_feat + 1
    logger.info(f"Inferred {n_features} features from XGBoost text dump")
    return n_features
