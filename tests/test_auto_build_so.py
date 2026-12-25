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
    assert plan.method in (
        "branch_free",
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_hybrid_blend_regroup",
    )
    samples = x_test[20:23].astype(np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = Path(tmpdir) / "auto_hybrid.so"
        treemodel2cpp.build_so(model, save_path=so_path, method="auto")
        for row in samples:
            expected = float(model.predict(row.reshape(1, -1), raw_score=True)[0])
            assert abs(_predict_so(so_path, row) - expected) < 1e-4


def test_target_isa_controls_generation_and_auto_plan() -> None:
    import pytest
    from catboost import CatBoostClassifier
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    x_train, x_test, y_train, _ = train_test_split(
        X, y, test_size=100, random_state=42, stratify=y
    )
    model = CatBoostClassifier(
        iterations=16,
        depth=4,
        learning_rate=0.1,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train)

    plan_avx2 = treemodel2cpp.analyze_auto_selection(
        model, target_isa="avx2", measure=False
    )
    assert plan_avx2.simd_enabled
    assert plan_avx2.simd_isa == "avx2"
    assert not plan_avx2.supports_avx512

    plan_avx512 = treemodel2cpp.analyze_auto_selection(
        model, target_isa="avx512", measure=False
    )
    assert plan_avx512.simd_enabled
    assert plan_avx512.simd_isa == "avx512"
    assert plan_avx512.supports_avx512

    plan_scalar = treemodel2cpp.analyze_auto_selection(
        model, target_isa="scalar", measure=False
    )
    assert not plan_scalar.simd_enabled
    assert plan_scalar.method == "oblivious_scalar"

    with pytest.raises(ValueError, match="cannot be combined"):
        treemodel2cpp.analyze_auto_selection(
            model, target_isa="avx2", supports_avx2=True, measure=False
        )

    samples = x_test[:3].astype(np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "isa_avx512.hpp"
        treemodel2cpp.gen_header(
            model,
            save_path=header,
            method="oblivious_simd_blend_regroup",
            target_isa="avx512",
        )
        text = header.read_text()
        assert "_mm512_mask_blend_ps" in text
        assert "__m256_blendv_ps" not in text

        with pytest.raises(ValueError, match="SIMD target_isa"):
            treemodel2cpp.gen_header(
                model,
                save_path=tmp / "scalar_simd.hpp",
                method="oblivious_simd",
                target_isa="scalar",
            )
        with pytest.raises(ValueError, match="SIMD target_isa"):
            treemodel2cpp.gen_header(
                model,
                save_path=tmp / "scalar_hybrid_blend.hpp",
                method="oblivious_hybrid_blend",
                target_isa="scalar",
            )
        with pytest.raises(ValueError, match="SIMD target_isa"):
            treemodel2cpp.gen_header(
                model,
                save_path=tmp / "scalar_soa.hpp",
                method="soa",
                target_isa="scalar",
            )
        with pytest.raises(ValueError, match="requires float_type='float'"):
            treemodel2cpp.gen_header(
                model,
                save_path=tmp / "double_soa.hpp",
                method="soa",
                float_type="double",
            )
        with pytest.raises(ValueError, match="conflicts with supports_avx512"):
            from treemodel2cpp.generators.oblivious_hybrid_generator import (
                ObliviousHybridGenerator,
            )

            ObliviousHybridGenerator(supports_avx512=True, simd_isa="avx2")
        with pytest.raises(ValueError, match="Invalid target_isa"):
            treemodel2cpp.gen_header(
                model,
                save_path=tmp / "bad_isa.hpp",
                method="auto",
                target_isa="sse2",
            )

        so_path = treemodel2cpp.build_so(
            model,
            save_path=tmp / "isa_avx2.so",
            method="oblivious_simd_blend_regroup",
            target_isa="avx2",
        )
        for row in samples:
            expected = float(
                model.predict(row.reshape(1, -1), prediction_type="RawFormulaVal")[0]
            )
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
        "oblivious_simd_blend_regroup",
        "oblivious_hybrid_blend_regroup",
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
