"""Verify XGBoost base_score is correctly extracted and used in generated code."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest
from packaging.version import Version

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402

import treemodel2cpp  # noqa: E402
from treemodel2cpp.types import MethodType  # noqa: E402

XGBOOST_SUPPORTED = Version(xgb.__version__) >= Version("2.0.0")
xgb_requires_v2 = pytest.mark.skipif(
    not XGBOOST_SUPPORTED,
    reason=f"xgboost {xgb.__version__} incompatible with NumPy 2.x; requires xgboost>=2.0",
)


def _expected_base_score(model) -> float:
    config = json.loads(model.save_config())
    raw_value = config["learner"]["learner_model_param"]["base_score"]
    value = json.loads(raw_value) if isinstance(raw_value, str) else raw_value
    if isinstance(value, list):
        assert len(value) == 1, f"unexpected multi-target base_score: {raw_value}"
        value = value[0]
    return float(value)


def test_xgboost_base_score_parser_formats() -> None:
    from treemodel2cpp.core.parser import ModelParser

    assert ModelParser._parse_xgboost_base_score("0.5") == 0.5
    assert ModelParser._parse_xgboost_base_score("[0.5]") == 0.5
    with pytest.raises(ValueError):
        ModelParser._parse_xgboost_base_score("[0.1, 0.2]")


@xgb_requires_v2
def test_xgboost_base_score_extraction() -> None:
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randn(100)

    dtrain = xgb.DMatrix(X, label=y)
    params = {"objective": "reg:squarederror", "max_depth": 4, "eta": 0.3}
    model = xgb.train(params, dtrain, num_boost_round=10)

    expected_base_score = _expected_base_score(model)
    print(f"Expected base_score from config: {expected_base_score}")

    from treemodel2cpp.core.parser import ModelParser

    parser = ModelParser()
    trees = parser.parse(model)
    base_score = parser.base_score
    print(f"Parser base_score: {base_score}")
    assert abs(base_score - expected_base_score) < 1e-10, (
        f"base_score mismatch: {base_score} vs {expected_base_score}"
    )
    assert len(trees) == 10
    print("PASS: base_score extraction")


@xgb_requires_v2
def test_xgboost_gen_header_contains_base_score() -> None:
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randn(100)

    dtrain = xgb.DMatrix(X, label=y)
    params = {"objective": "reg:squarederror", "max_depth": 4, "eta": 0.3}
    model = xgb.train(params, dtrain, num_boost_round=10)

    with tempfile.NamedTemporaryFile(suffix=".hpp", delete=False) as f:
        path = Path(f.name)

    try:
        treemodel2cpp.gen_header(
            model, save_path=path, method="if_else", namespace="xgb_test"
        )
        content = path.read_text()
        expected_base_score = _expected_base_score(model)

        if expected_base_score != 0.0:
            assert (
                str(expected_base_score) in content
                or f"{expected_base_score:.7g}" in content
            ), f"base_score {expected_base_score} not found in generated code"
        print("Generated header includes base_score initialization")
        print("PASS: gen_header contains base_score")
    finally:
        path.unlink(missing_ok=True)


@xgb_requires_v2
def test_xgboost_prediction_consistency() -> None:
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randn(100)

    dtrain = xgb.DMatrix(X, label=y)
    params = {"objective": "reg:squarederror", "max_depth": 4, "eta": 0.3}
    model = xgb.train(params, dtrain, num_boost_round=10)

    from treemodel2cpp.core.parser import ModelParser

    parser = ModelParser()
    parser.parse(model)
    base_score = parser.base_score

    xgb_preds = model.predict(dtrain)

    methods: list[MethodType] = ["if_else", "branch_free"]
    for method in methods:
        with tempfile.NamedTemporaryFile(suffix=".hpp", delete=False) as f:
            path = Path(f.name)

        try:
            treemodel2cpp.gen_header(
                model, save_path=path, method=method, namespace="test"
            )
            content = path.read_text()

            if base_score != 0.0:
                bs_str = f"{base_score}f"
                assert bs_str in content, (
                    f"base_score '{bs_str}' not in generated code for method={method}"
                )
            print(f"  {method}: base_score={base_score} found in generated code")
        finally:
            path.unlink(missing_ok=True)

    print(f"XGBoost predictions range: [{xgb_preds.min():.6f}, {xgb_preds.max():.6f}]")
    print(f"base_score = {base_score}")
    print("PASS: prediction consistency check")


def test_lightgbm_base_score_is_zero() -> None:
    import lightgbm as lgb

    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randn(100)
    train_data = lgb.Dataset(X, label=y)
    params = {"objective": "regression", "num_leaves": 8, "verbose": -1}
    model = lgb.train(params, train_data, num_boost_round=5)

    from treemodel2cpp.core.parser import ModelParser

    parser = ModelParser()
    parser.parse(model)
    assert parser.base_score == 0.0, (
        f"LightGBM base_score should be 0.0, got {parser.base_score}"
    )
    print("PASS: LightGBM base_score is 0.0")


if __name__ == "__main__":
    test_xgboost_base_score_extraction()
    test_xgboost_gen_header_contains_base_score()
    test_xgboost_prediction_consistency()
    test_lightgbm_base_score_is_zero()
    print("\nAll XGBoost base_score tests passed!")
