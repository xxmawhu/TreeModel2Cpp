"""
Auto-detect model loader supporting multiple formats.

Supported formats:
- XGBoost native (.model, .bin) - binary format
- XGBoost JSON (.json)
- LightGBM native (.txt, .lgb, .booster) - text format
- LightGBM binary
- CatBoost native (.cbm, .catboost)
- CatBoost JSON (.json)
- Pickle (.pkl, .pickle)
- Joblib (.joblib)

Strategy: Try loading with each framework in sequence, return first successful load.
No reliance on file extension or magic bytes - purely content-based detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from loguru import logger


@dataclass
class LoadResult:
    model: Any
    framework: str
    loader_name: str


class ModelLoader:
    def __init__(self) -> None:
        self._loaders: list[tuple[str, "Callable[[Path], Any]"]] = []
        self._register_loaders()

    def _register_loaders(self) -> None:
        self._loaders = [
            ("xgboost_native", self._load_xgboost_native),
            ("xgboost_json", self._load_xgboost_json),
            ("lightgbm_text", self._load_lightgbm_text),
            ("lightgbm_binary", self._load_lightgbm_binary),
            ("catboost_native", self._load_catboost_native),
            ("catboost_json", self._load_catboost_json),
            ("joblib", self._load_joblib),
            ("pickle", self._load_pickle),
        ]

    def load(self, path: str | Path) -> LoadResult:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        if path.stat().st_size == 0:
            raise ValueError(f"Model file is empty: {path}")

        logger.info(f"Auto-detecting model format for: {path}")

        for loader_name, loader_func in self._loaders:
            try:
                model = loader_func(path)
                framework = loader_name.split("_")[0]
                logger.info(f"Successfully loaded with {loader_name}")
                return LoadResult(
                    model=model, framework=framework, loader_name=loader_name
                )
            except Exception as e:
                logger.debug(f"{loader_name} failed: {e}")
                continue

        raise ValueError(
            f"Failed to load model from {path}. "
            f"Tried all loaders: {[n for n, _ in self._loaders]}. "
            f"Ensure the model is from LightGBM, XGBoost, or CatBoost."
        )

    def _load_xgboost_native(self, path: Path) -> Any:
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(str(path))
        _ensure_cpu_predictor(booster)
        return booster

    def _load_xgboost_json(self, path: Path) -> Any:
        import json

        content = path.read_text(encoding="utf-8")
        data = json.loads(content)

        if "learner" not in data:
            raise ValueError("Not XGBoost JSON format: missing 'learner' key")

        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(str(path))
        _ensure_cpu_predictor(booster)
        return booster

    def _load_lightgbm_text(self, path: Path) -> Any:
        import lightgbm as lgb

        content = path.read_text(encoding="utf-8")

        if "Tree=" not in content and "tree_info" not in content:
            raise ValueError("Not LightGBM text format")

        booster = lgb.Booster(model_file=str(path))
        return booster

    def _load_lightgbm_binary(self, path: Path) -> Any:
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(path))
        return booster

    def _load_catboost_native(self, path: Path) -> Any:

        try:
            from catboost import CatBoost

            model = CatBoost()
            model.load_model(str(path))
            return model
        except ImportError:
            raise ImportError("CatBoost not installed")

    def _load_catboost_json(self, path: Path) -> Any:
        import json

        content = path.read_text(encoding="utf-8")
        data = json.loads(content)

        if "oblivious_trees" not in data and "trees" not in data:
            raise ValueError("Not CatBoost JSON format")

        from catboost import CatBoost

        model = CatBoost()
        model.load_model(str(path), format="json")
        return model

    def _load_joblib(self, path: Path) -> Any:
        import joblib

        model = joblib.load(str(path))
        self._validate_framework_model(model)
        return model

    def _load_pickle(self, path: Path) -> Any:
        import pickle

        with open(path, "rb") as f:
            model = pickle.load(f)

        self._validate_framework_model(model)
        return model

    def _validate_framework_model(self, model: Any) -> Any:
        module = type(model).__module__

        valid_prefixes = ("lightgbm", "xgboost", "catboost", "sklearn")
        if not any(module.startswith(p) for p in valid_prefixes):
            raise ValueError(
                f"Pickle/joblib contains unsupported model type: {module}.{type(model).__name__}"
            )

        if module.startswith("xgboost.sklearn"):
            if hasattr(model, "get_booster"):
                return model.get_booster()

        if module.startswith("lightgbm.sklearn"):
            if hasattr(model, "booster_"):
                return model.booster_

        if module.startswith("catboost"):
            pass

        return model


def _ensure_cpu_predictor(booster: Any) -> None:
    """Force CPU predictor for GPU-trained XGBoost models.

    Models trained with ``gpu_predictor`` will return constant 0.5
    (sigmoid of 0) on machines without a GPU.  This helper detects
    that situation and switches to ``cpu_predictor`` so that
    ``model.predict()`` works correctly on any machine.

    The switch is **only** applied when the saved predictor is GPU-based.
    CPU-trained models are left untouched.
    """
    try:
        attrs = booster.attributes()
        predictor = attrs.get("SAVED_PARAM_predictor", "")
        if "gpu" in predictor.lower():
            booster.set_param({"predictor": "cpu_predictor"})
            logger.info(
                f"GPU-trained model detected (predictor={predictor}), "
                f"forced cpu_predictor for CPU inference compatibility"
            )
    except Exception:
        # Silently ignore if attributes() is unavailable
        pass


def load_model(path: str | Path) -> LoadResult:
    loader = ModelLoader()
    return loader.load(path)
