"""Tests for optional double accumulation in generated headers."""

from __future__ import annotations

import ctypes
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import treemodel2cpp


def _small_model() -> Any:
    import lightgbm as lgb

    rng = np.random.RandomState(42)
    x = rng.randn(80, 6)
    y = rng.randn(80)
    return lgb.train(
        {
            "objective": "regression",
            "num_leaves": 8,
            "verbose": -1,
            "num_threads": 1,
        },
        lgb.Dataset(x, label=y),
        num_boost_round=8,
    )


@pytest.mark.parametrize(
    "method",
    [
        "branch_free",
        "soa",
        "oblivious_scalar",
        "oblivious_simd",
        "oblivious_hybrid",
    ],
)
def test_accum_double_returns_double(method: str, tmp_path: Path) -> None:
    model = _small_model()
    header = tmp_path / f"{method}.hpp"
    treemodel2cpp.gen_header(
        model,
        save_path=header,
        namespace="acc_test",
        method=method,  # type: ignore[arg-type]
        accum_double=True,
    )
    content = header.read_text()
    assert "inline double predict(" in content


def test_accum_double_cstyle_rejected(tmp_path: Path) -> None:
    model = _small_model()
    with pytest.raises(ValueError, match="accum_double"):
        treemodel2cpp.gen_header(
            model,
            save_path=tmp_path / "bad.h",
            cstyle=True,
            accum_double=True,
        )


def test_build_so_accum_double_matches_model(tmp_path: Path) -> None:
    model = _small_model()
    so_path = tmp_path / "acc.so"
    treemodel2cpp.build_so(
        model,
        save_path=so_path,
        method="oblivious_scalar",
        accum_double=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.predict.restype = ctypes.c_float
    lib.predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
    rng = np.random.RandomState(7)
    samples = rng.randn(5, 6).astype(np.float32)
    for row in samples:
        arr = (ctypes.c_float * len(row))(*[float(v) for v in row])
        got = float(lib.predict(arr))
        expected = float(model.predict(row.reshape(1, -1), raw_score=True)[0])
        assert abs(got - expected) < 1e-5
