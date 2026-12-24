"""Regression tests for split-threshold precision and XGBoost base_score."""

from __future__ import annotations

import ctypes
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
from packaging.version import Version
from typing import Any

_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import treemodel2cpp  # noqa: E402
from treemodel2cpp.core.parser import ModelParser, _to_float32  # noqa: E402
from treemodel2cpp.core.tree import TreeData, _float32_threshold  # noqa: E402
from treemodel2cpp.generators.cpp_generator import CPPGenerator  # noqa: E402
from treemodel2cpp.generators.oblivious_scalar_generator import (  # noqa: E402
    ObliviousScalarGenerator,
)
from treemodel2cpp.generators.soa_nopad_generator import SoaNoPadGenerator  # noqa: E402


def _boundary_tree() -> TreeData:
    # Threshold whose nearest float32 rounds to exactly the float32 feature
    # value 64.925 (64.92500305175781). Comparing in double puts that feature
    # above the threshold (right branch), so the rounded threshold must not be
    # emitted as 64.925f for the <= comparison.
    return TreeData(
        tree_id=0,
        num_leaves=2,
        split_feature=[0],
        threshold=[64.92500000000003],
        left_child=[-1],
        right_child=[-2],
        leaf_value=[1.0, 0.0],
        use_strict_lt=False,
    )


def _compile_and_predict_header(header: Path, namespace: str) -> float:
    tmp = header.parent
    cpp = tmp / f"main_{namespace}.cpp"
    exe = tmp / f"main_{namespace}"
    cpp.write_text(
        f'''#include "{header}"
#include <cstdio>

int main() {{
    const float x[1] = {{64.925f}};
    std::printf("%.9g\\n", static_cast<double>({namespace}::predict(x, 1)));
    return 0;
}}
'''
    )
    import subprocess

    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-mavx2", str(cpp), "-o", str(exe)], check=True
    )
    return float(subprocess.check_output([str(exe)], text=True).strip())


def test_float32_threshold_equivalence() -> None:
    th = 64.92500000000003
    lo = _float32_threshold(th, use_strict_lt=False)
    hi = _float32_threshold(th, use_strict_lt=True)
    assert np.float32(lo) <= th
    assert np.float32(hi) >= th
    assert np.float32(64.925) > np.float32(lo)
    assert not (np.float32(64.925) < np.float32(hi))


def test_branch_free_threshold_boundary() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        header = Path(tmpdir) / "bf.hpp"
        CPPGenerator(namespace="bf_test", method="branch_free").generate(
            [_boundary_tree()], header
        )
        assert _compile_and_predict_header(header, "bf_test") == 0.0


def test_soa_threshold_boundary() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        header = Path(tmpdir) / "soa.hpp"
        SoaNoPadGenerator(namespace="soa_test").generate([_boundary_tree()] * 9, header)
        assert _compile_and_predict_header(header, "soa_test") == 0.0


def test_oblivious_threshold_boundary() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        header = Path(tmpdir) / "obl.hpp"
        ObliviousScalarGenerator(namespace="obl_test").generate(
            [_boundary_tree()], header
        )
        assert _compile_and_predict_header(header, "obl_test") == 0.0


def _xgboost_v2_or_skip() -> Any:
    xgb = pytest.importorskip("xgboost")
    if Version(xgb.__version__) < Version("2.0.0"):
        pytest.skip(f"xgboost {xgb.__version__} < 2.0.0")
    return xgb


def test_xgboost_threshold_snapped_to_float32() -> None:
    # Decimal dump slightly above the exact float32 value must snap back to
    # that float32 so strict-< comparisons keep the library's split result.
    text = "0:[f0<0.06053001] yes=1,no=2,missing=2\n\t1:leaf=-1\n\t2:leaf=1\n"
    tree = ModelParser._parse_xgboost_text_tree(text)
    assert tree.threshold[0] == _to_float32(0.06053001)

    xgb = _xgboost_v2_or_skip()

    rng = np.random.default_rng(7)
    x = rng.normal(size=(100, 4)).astype(np.float32)
    y = (rng.random(100) < 0.4).astype(np.float32)
    model = xgb.train(
        {"objective": "binary:logistic", "max_depth": 2, "seed": 7, "nthread": 1},
        xgb.DMatrix(x, label=y),
        num_boost_round=5,
    )
    parser = ModelParser()
    trees = parser.parse(model)
    for t in trees:
        for th in t.threshold:
            assert th == _to_float32(th)


def test_xgboost_base_score_transform() -> None:
    p = 0.37
    assert ModelParser._xgboost_base_score_to_margin(p, "binary:logistic") == math.log(
        p / (1 - p)
    )
    assert ModelParser._xgboost_base_score_to_margin(p, "reg:logistic") == math.log(
        p / (1 - p)
    )
    assert ModelParser._xgboost_base_score_to_margin(0.37, "count:poisson") == math.log(
        0.37
    )
    assert ModelParser._xgboost_base_score_to_margin(0.37, "reg:squarederror") == 0.37


def test_xgboost_logistic_base_score_matches_python_margin() -> None:
    xgb = _xgboost_v2_or_skip()

    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 4)).astype(np.float32)
    y = (rng.random(200) < 0.4).astype(np.float32)
    model = xgb.train(
        {
            "objective": "binary:logistic",
            "max_depth": 3,
            "eta": 0.2,
            "seed": 42,
            "nthread": 1,
            "verbosity": 0,
        },
        xgb.DMatrix(x, label=y),
        num_boost_round=5,
    )
    import json

    config = json.loads(model.save_config())
    raw = float(json.loads(config["learner"]["learner_model_param"]["base_score"])[0])
    parser = ModelParser()
    parser.parse(model)
    assert math.isclose(parser.base_score, math.log(raw / (1.0 - raw)), rel_tol=1e-12)
    expected = np.asarray(
        model.predict(xgb.DMatrix(x[:10]), output_margin=True), dtype=np.float64
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = Path(tmpdir) / "xgb.so"
        treemodel2cpp.build_so(model, save_path=so_path, method="branch_free")
        lib = ctypes.CDLL(str(so_path))
        lib.predict.restype = ctypes.c_float
        lib.predict.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        got = np.array(
            [float(lib.predict((ctypes.c_float * 4)(*row), 4)) for row in x[:10]]
        )
    np.testing.assert_allclose(got, expected, atol=1e-4)
