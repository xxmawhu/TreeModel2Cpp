"""Build_so tests for auto-selected oblivious hybrid and SIMD methods.

DESIGN BACKGROUND: Confirm build_so auto selection compiles and exposes the
C ABI prediction for hybrid and oblivious_simd methods.
DESIGN RATIONALE: Validate generated shared libraries through ctypes against
framework predictions.
EVIDENCE: Both tests compile with -O3 -march=native -mavx2 and assert error
below 1e-4.
DEPENDENCIES: pytest, numpy, lightgbm, catboost, sklearn.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import treemodel2cpp


def _predict_so(so_path: Path, row: np.ndarray) -> float:
    import ctypes

    lib = ctypes.CDLL(str(so_path))
    lib.predict.restype = ctypes.c_float
    lib.predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
    arr = (ctypes.c_float * len(row))(*[float(v) for v in row])
    return float(lib.predict(arr))


def test_build_so_auto_hybrid_ctypes() -> None:
    import lightgbm as lgb
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    x_train, x_test, y_train, _ = train_test_split(
        X, y, test_size=100, random_state=42, stratify=y
    )
    model = lgb.train(
        {
            "objective": "binary",
            "num_leaves": 31,
            "max_depth": -1,
            "learning_rate": 0.1,
            "seed": 42,
            "verbose": -1,
            "num_threads": 1,
        },
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=20,
    )
    static_plan = treemodel2cpp.analyze_auto_selection(model, measure=False)
    assert static_plan.method == "oblivious_hybrid"
    plan = treemodel2cpp.analyze_auto_selection(model)
    assert plan.method in ("branch_free", "oblivious_hybrid", "oblivious_hybrid_blend")
    samples = x_test[20:23].astype(np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = Path(tmpdir) / "auto_hybrid.so"
        treemodel2cpp.build_so(model, save_path=so_path, method="auto")
        for row in samples:
            expected = float(model.predict(row.reshape(1, -1), raw_score=True)[0])
            assert abs(_predict_so(so_path, row) - expected) < 1e-4


def test_build_so_auto_oblivious_simd_ctypes() -> None:
    from catboost import CatBoostClassifier
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    x_train, x_test, y_train, _ = train_test_split(
        X, y, test_size=100, random_state=42, stratify=y
    )
    model = CatBoostClassifier(
        iterations=20,
        depth=5,
        learning_rate=0.1,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train)
    static_plan = treemodel2cpp.analyze_auto_selection(model, measure=False)
    assert static_plan.method in ("oblivious_simd", "oblivious_scalar")
    plan = treemodel2cpp.analyze_auto_selection(model)
    assert plan.method in (
        "branch_free",
        "soa",
        "soa_dedup",
        "soa_dedup_blend",
        "oblivious_simd",
        "oblivious_scalar",
        "oblivious_hybrid_blend",
    )
    samples = x_test[:3].astype(np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = Path(tmpdir) / "auto_oblivious.so"
        treemodel2cpp.build_so(model, save_path=so_path, method="auto")
        for row in samples:
            expected = float(
                model.predict(row.reshape(1, -1), prediction_type="RawFormulaVal")[0]
            )
            assert abs(_predict_so(so_path, row) - expected) < 1e-4
