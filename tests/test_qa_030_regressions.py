"""Regression tests for 0.3.0 QA issues (NaN routing, symbols, fail-closed).

DESIGN BACKGROUND:
    0.3.0 QA reported 10 classes of prediction errors/capability limits:
    GNU_UNIQUE symbol collision across generated .so files, NaN missing-value
    routing for LightGBM/XGBoost/CatBoost, ignored CatBoost scale, silent wrong
    output for categorical/multiclass/linear_tree models, single-leaf SoA
    compile failure, empty-batch vector division by zero, and branch_free
    traversal group optimization (H13).
DESIGN RATIONALE:
    Each test pins the observable contract of the fix: numeric agreement with
    framework raw margins (tolerance 1e-4), absence of exported
    STB_GNU_UNIQUE symbols, explicit readable ValueError for unsupported
    capabilities, and safe empty-batch handling at -O0/-O2.
EVIDENCE:
    QA report reports/treemodel2cpp-qa-report-20261230.md and issue
    20261231-065639-a18353cc.
DEPENDENCIES:
    pytest, numpy, lightgbm, xgboost, catboost, pandas, g++, ctypes.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import treemodel2cpp  # noqa: E402
from treemodel2cpp.core.tree import TreeData  # noqa: E402
from treemodel2cpp.generators.cpp_generator import CPPGenerator  # noqa: E402


def _predict_so(so_path: Path, X: np.ndarray) -> np.ndarray:
    lib = ctypes.CDLL(str(so_path))
    lib.predict.restype = ctypes.c_float
    lib.predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
    rows = np.asarray(X, dtype=np.float32)
    n_features = rows.shape[1]
    out = []
    for row in rows:
        arr = (ctypes.c_float * n_features)(*[float(v) for v in row])
        out.append(float(lib.predict(arr)))
    return np.asarray(out, dtype=np.float64)


def _nm_unique_symbols(so_path: Path) -> list[str]:
    output = subprocess.check_output(["nm", "-D", str(so_path)], text=True)
    return [
        line for line in output.splitlines() if line.startswith("u ") or " u " in line
    ]


def _train_lgb_missing():
    import lightgbm as lgb

    rng = np.random.default_rng(101)
    X = rng.normal(size=(180, 4)).astype(np.float32)
    y = (X[:, 0] + 0.4 * rng.normal(size=180)).astype(np.float32)
    Xm = X.copy()
    Xm[rng.random(X.shape) < 0.2] = np.nan
    model = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 7,
            "min_data_in_leaf": 5,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(Xm, label=y),
        num_boost_round=4,
    )
    eval_rows = Xm[:16].copy()
    eval_rows[0, 0] = np.nan
    eval_rows[1, :] = np.nan
    return model, eval_rows


def _train_xgb_missing():
    import xgboost as xgb
    from packaging.version import Version

    if Version(xgb.__version__) < Version("2.0.0"):
        pytest.skip(f"xgboost {xgb.__version__} < 2.0.0 requires NumPy 2.x")

    rng = np.random.default_rng(102)
    X = rng.normal(size=(180, 4)).astype(np.float32)
    y = (X[:, 0] - 0.3 * X[:, 1]).astype(np.float32)
    Xm = X.copy()
    Xm[rng.random(X.shape) < 0.2] = np.nan
    model = xgb.train(
        {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.2,
            "seed": 7,
            "nthread": 1,
        },
        xgb.DMatrix(Xm, label=y),
        num_boost_round=4,
    )
    eval_rows = Xm[:16].copy()
    eval_rows[0, 0] = np.nan
    eval_rows[1, :] = np.nan
    return model, eval_rows


def _train_cat_missing():
    from catboost import CatBoostRegressor

    rng = np.random.default_rng(103)
    X = rng.normal(size=(180, 4)).astype(np.float32)
    y = (0.8 * X[:, 0] + 0.5 * X[:, 2]).astype(np.float32)
    Xm = X.copy()
    Xm[rng.random(X.shape) < 0.2] = np.nan
    model = CatBoostRegressor(
        iterations=4,
        depth=3,
        learning_rate=0.2,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(Xm, y)
    eval_rows = Xm[:16].copy()
    eval_rows[0, 0] = np.nan
    eval_rows[1, :] = np.nan
    return model, eval_rows


def test_nan_routing_three_frameworks(tmp_path: Path) -> None:
    lgb_model, lgb_X = _train_lgb_missing()
    xgb_model, xgb_X = _train_xgb_missing()
    cat_model, cat_X = _train_cat_missing()

    expected_lgb = np.asarray(
        lgb_model.predict(lgb_X, raw_score=True), dtype=np.float64
    )
    import xgboost as xgb

    expected_xgb = np.asarray(
        xgb_model.predict(xgb.DMatrix(xgb_X), output_margin=True), dtype=np.float64
    )
    expected_cat = np.asarray(
        cat_model.predict(cat_X, prediction_type="RawFormulaVal"), dtype=np.float64
    )

    for name, model, X, expected in (
        ("lgb", lgb_model, lgb_X, expected_lgb),
        ("xgb", xgb_model, xgb_X, expected_xgb),
        ("cat", cat_model, cat_X, expected_cat),
    ):
        so_path = tmp_path / f"{name}_missing.so"
        treemodel2cpp.build_so(
            model,
            save_path=so_path,
            method="branch_free",
            target_isa="avx2",
        )
        got = _predict_so(so_path, X)
        assert np.all(np.abs(got - expected) < 1e-4), name

    # Right-routed / mixed missing directions must not silently use an
    # oblivious/SoA layout; auto falls back to branch_free.
    plan = treemodel2cpp.analyze_auto_selection(xgb_model, measure=False)
    assert plan.method == "branch_free"
    assert "missing-value routing" in plan.reason
    assert treemodel2cpp.select_method(xgb_model, measure=False) == "branch_free"
    with pytest.raises(ValueError, match="NaN missing-value routing"):
        treemodel2cpp.gen_header(
            xgb_model,
            save_path=tmp_path / "unsupported_missing.hpp",
            method="oblivious_simd",
        )
    # Left-routed CatBoost NaN splits are safe for oblivious SIMD; auto must
    # still produce accurate predictions.
    auto_header = tmp_path / "auto_cat_missing.hpp"
    treemodel2cpp.gen_header(
        cat_model, save_path=auto_header, namespace="ml", method="auto"
    )
    cpp = tmp_path / "auto_cat_main.cpp"
    exe = tmp_path / "auto_cat_main"
    cpp.write_text(
        f'''#include "{auto_header}"
#include <cstdio>
int main() {{
    const float row[4] = {{0.5f, -0.25f, 1.0f, 0.0f}};
    std::printf("%.9g\\n", static_cast<double>(ml::predict(row, 4)));
    return 0;
}}
'''
    )
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-mavx2", str(cpp), "-o", str(exe)],
        check=True,
    )
    auto_got = float(subprocess.check_output([str(exe)], text=True).strip())
    auto_exp = float(
        cat_model.predict(
            np.array([[0.5, -0.25, 1.0, 0.0]], dtype=np.float32),
            prediction_type="RawFormulaVal",
        )[0]
    )
    assert abs(auto_got - auto_exp) < 1e-4


def test_catboost_scale_and_bias(tmp_path: Path) -> None:
    from catboost import CatBoostRegressor

    rng = np.random.default_rng(104)
    X = rng.normal(size=(120, 3)).astype(np.float32)
    y = (X[:, 0] + 0.2 * rng.normal(size=120)).astype(np.float32)
    model = CatBoostRegressor(
        iterations=4,
        depth=3,
        learning_rate=0.2,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(X, y)
    model.set_scale_and_bias(2.5, 1.25)
    expected = np.asarray(
        model.predict(X[:12], prediction_type="RawFormulaVal"), dtype=np.float64
    )
    so_path = tmp_path / "cat_scale.so"
    treemodel2cpp.build_so(
        model,
        save_path=so_path,
        method="branch_free",
        target_isa="avx2",
    )
    got = _predict_so(so_path, X[:12])
    assert np.all(np.abs(got - expected) < 1e-4)


def test_multi_so_no_gnu_unique_and_dual_load(tmp_path: Path) -> None:
    from catboost import CatBoostRegressor

    rng = np.random.default_rng(105)
    X = rng.normal(size=(80, 3)).astype(np.float32)
    y_a = (X[:, 0] + 0.5 * X[:, 1]).astype(np.float32)
    y_b = (-X[:, 0] + X[:, 2]).astype(np.float32)
    model_a = CatBoostRegressor(
        iterations=3,
        depth=2,
        learning_rate=0.3,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    ).fit(X, y_a)
    model_b = CatBoostRegressor(
        iterations=3,
        depth=2,
        learning_rate=0.3,
        random_seed=11,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    ).fit(X, y_b)
    so_a = tmp_path / "a.so"
    so_b = tmp_path / "b.so"
    treemodel2cpp.build_so(
        model_a, save_path=so_a, method="oblivious_simd", target_isa="avx2"
    )
    treemodel2cpp.build_so(
        model_b, save_path=so_b, method="oblivious_simd", target_isa="avx2"
    )
    assert _nm_unique_symbols(so_a) == []
    assert _nm_unique_symbols(so_b) == []

    X_eval = X[:8]
    exp_a = np.asarray(model_a.predict(X_eval, prediction_type="RawFormulaVal"))
    exp_b = np.asarray(model_b.predict(X_eval, prediction_type="RawFormulaVal"))
    # Load both libraries in fresh processes in both orders so the dynamic
    # linker resolves any colliding symbols; neither library may cross-read.
    x_path = tmp_path / "x.npy"
    exp_a_path = tmp_path / "exp_a.npy"
    exp_b_path = tmp_path / "exp_b.npy"
    np.save(x_path, X_eval.astype(np.float32))
    np.save(exp_a_path, exp_a)
    np.save(exp_b_path, exp_b)
    script = """
import ctypes, sys, numpy as np
so_a, so_b, x_path, exp_a_path, exp_b_path = sys.argv[1:]
X = np.load(x_path)
def predict(so, X):
    lib = ctypes.CDLL(so)
    lib.predict.restype = ctypes.c_float
    lib.predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
    out = []
    for row in X:
        arr = (ctypes.c_float * row.size)(*[float(v) for v in row])
        out.append(float(lib.predict(arr)))
    return np.asarray(out)
libs = [(so_a, np.load(exp_a_path)), (so_b, np.load(exp_b_path))]
if sys.argv[0] == "reverse":
    libs = libs[::-1]
for so, exp in libs:
    got = predict(so, X)
    assert float(np.max(np.abs(got - exp))) < 1e-4
"""
    for arg in ("forward", "reverse"):
        subprocess.run(
            [
                sys.executable,
                "-c",
                script.replace("sys.argv[0]", repr(arg)),
                str(so_a),
                str(so_b),
                str(x_path),
                str(exp_a_path),
                str(exp_b_path),
            ],
            check=True,
        )


def test_unsupported_capabilities_fail_closed(tmp_path: Path) -> None:
    import lightgbm as lgb
    import pandas as pd
    from catboost import CatBoostClassifier, CatBoostRegressor

    rng = np.random.default_rng(106)
    X = rng.normal(size=(120, 4)).astype(np.float32)
    y_reg = (X[:, 0] + X[:, 1]).astype(np.float32)
    y_cls = np.digitize(y_reg, [-0.4, 0.4]).astype(np.int32)

    lgb_multi = lgb.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 4,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X, label=y_cls),
        num_boost_round=2,
    )
    with pytest.raises(ValueError, match="multiclass"):
        treemodel2cpp.gen_header(
            lgb_multi, save_path=tmp_path / "lgb_multi.hpp", method="branch_free"
        )

    lgb_linear = lgb.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "num_leaves": 4,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X, label=y_reg, params={"linear_tree": True}),
        num_boost_round=2,
    )
    with pytest.raises(ValueError, match="linear_tree"):
        treemodel2cpp.gen_header(
            lgb_linear, save_path=tmp_path / "lgb_linear.hpp", method="branch_free"
        )

    X_cat = X.copy()
    cat_values = rng.integers(0, 6, size=120).astype(np.float32)
    X_cat[:, 0] = cat_values
    y_cat = (np.sin(cat_values) * 2.0 + X[:, 1]).astype(np.float32)
    lgb_cat = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "min_data_per_group": 10,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X_cat, label=y_cat, categorical_feature=[0]),
        num_boost_round=10,
    )
    with pytest.raises(ValueError, match="categorical"):
        treemodel2cpp.gen_header(
            lgb_cat, save_path=tmp_path / "lgb_cat.hpp", method="branch_free"
        )

    cat_cat = CatBoostRegressor(
        iterations=2,
        depth=2,
        cat_features=[0],
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_cat.fit(
        pd.DataFrame({"c": rng.integers(0, 5, size=120), "a": X[:, 1], "b": X[:, 2]}),
        y_reg,
    )
    with pytest.raises(ValueError, match="categorical"):
        treemodel2cpp.gen_header(
            cat_cat, save_path=tmp_path / "cat_cat.hpp", method="branch_free"
        )

    cat_multi = CatBoostClassifier(
        iterations=2,
        depth=2,
        loss_function="MultiClass",
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_multi.fit(X, y_cls)
    with pytest.raises(ValueError, match="multiclass/multi-output"):
        treemodel2cpp.gen_header(
            cat_multi, save_path=tmp_path / "cat_multi.hpp", method="branch_free"
        )

    for policy in ("Lossguide", "Depthwise"):
        cat_non_oblivious = CatBoostRegressor(
            iterations=2,
            depth=2,
            grow_policy=policy,
            min_data_in_leaf=5,
            random_seed=7,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        cat_non_oblivious.fit(X, y_reg)
        with pytest.raises(ValueError, match="non-oblivious"):
            treemodel2cpp.gen_header(
                cat_non_oblivious,
                save_path=tmp_path / f"cat_{policy}.hpp",
                method="branch_free",
            )


def test_single_leaf_soa_constant_forest(tmp_path: Path) -> None:
    import lightgbm as lgb

    X = np.random.default_rng(107).normal(size=(80, 3)).astype(np.float32)
    y = np.full(80, 2.5, dtype=np.float32)
    model = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 3,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        lgb.Dataset(X, label=y),
        num_boost_round=2,
    )
    expected = np.asarray(model.predict(X[:8], raw_score=True), dtype=np.float64)
    so_path = tmp_path / "lgb_const_soa.so"
    treemodel2cpp.build_so(model, save_path=so_path, method="soa", target_isa="avx2")
    got = _predict_so(so_path, X[:8])
    assert np.all(np.abs(got - expected) < 1e-4)


def test_empty_batch_vector_overload_o0_o2(tmp_path: Path) -> None:
    import lightgbm as lgb

    rng = np.random.default_rng(108)
    X = rng.normal(size=(60, 3)).astype(np.float32)
    y = X[:, 0].astype(np.float32)
    model = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 4,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X, label=y),
        num_boost_round=2,
    )
    header = tmp_path / "model.hpp"
    treemodel2cpp.gen_header(
        model, save_path=header, namespace="ml", method="branch_free"
    )
    cpp = tmp_path / "empty_batch.cpp"
    cpp.write_text(
        f'''#include "{header}"
#include <cstdio>
#include <vector>
int main() {{
    std::vector<float> features;
    std::vector<float> results;
    ml::predict_batch(features, 0, results, 1);
    std::printf("%zu\\n", results.size());
    return 0;
}}
'''
    )
    for opt in ("-O0", "-O2"):
        exe = tmp_path / f"empty_batch_{opt}.out"
        subprocess.run(
            ["g++", "-std=c++17", opt, "-mavx2", str(cpp), "-o", str(exe)],
            check=True,
        )
        out = subprocess.check_output([str(exe)], text=True).strip()
        assert out == "0"


def test_h13_branch_free_o3_and_constant_folding(tmp_path: Path) -> None:
    tree = TreeData(
        tree_id=0,
        num_leaves=2,
        split_feature=[0],
        threshold=[0.5],
        left_child=[-1],
        right_child=[-2],
        leaf_value=[1.0, 2.0],
        use_strict_lt=False,
    )
    const_tree = TreeData(
        tree_id=1,
        num_leaves=1,
        split_feature=[],
        threshold=[],
        left_child=[],
        right_child=[],
        leaf_value=[3.5],
        use_strict_lt=False,
    )
    header = tmp_path / "h13.hpp"
    CPPGenerator(namespace="h13", method="branch_free", group_size=10).generate(
        [tree, const_tree], header
    )
    text = header.read_text()
    assert 'optimize("O3")' in text
    assert 'optimize("Os")' not in text
    assert "3.5f" in text
    # The constant tree is folded into the group accumulator, not emitted as
    # a second ternary expression.
    assert text.count("pv +=") == 2  # one group assignment + one predict call

    samples = np.array([[0.0], [1.0]], dtype=np.float32)
    cpp = tmp_path / "h13_main.cpp"
    exe = tmp_path / "h13_main"
    cpp.write_text(
        f'''#include "{header}"
#include <cstdio>
int main() {{
    const float a[1] = {{0.0f}};
    const float b[1] = {{1.0f}};
    std::printf("%.6f %.6f\\n",
        static_cast<double>(h13::predict(a, 1)),
        static_cast<double>(h13::predict(b, 1)));
    return 0;
}}
'''
    )
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-mavx2", str(cpp), "-o", str(exe)],
        check=True,
    )
    got = [float(x) for x in subprocess.check_output([str(exe)], text=True).split()]
    expected = [4.5, 5.5]
    assert np.allclose(got, expected, atol=1e-6)
    assert samples.shape == (2, 1)


def test_h13_no_constant_tree_keeps_os(tmp_path: Path) -> None:
    """A forest without folded single-leaf trees must keep the 0.3.0 Os baseline."""
    trees = [
        TreeData(
            tree_id=i,
            num_leaves=2,
            split_feature=[0],
            threshold=[0.5 + i],
            left_child=[-1],
            right_child=[-2],
            leaf_value=[float(i), float(i) + 1.0],
            use_strict_lt=False,
        )
        for i in range(4)
    ]
    header = tmp_path / "h13_no_const.hpp"
    CPPGenerator(namespace="h13", method="branch_free", group_size=10).generate(
        trees, header
    )
    text = header.read_text()
    assert 'optimize("Os")' in text
    assert 'optimize("O3")' not in text

    if_else_header = tmp_path / "h13_no_const_if_else.hpp"
    CPPGenerator(namespace="h13", method="if_else", group_size=10).generate(
        trees, if_else_header
    )
    if_else_text = if_else_header.read_text()
    assert 'optimize("Os")' in if_else_text
    assert 'optimize("O3")' not in if_else_text
