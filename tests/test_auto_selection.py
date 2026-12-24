"""Tests for computable auto-selection criteria and per-tree hybrid generation.

DESIGN BACKGROUND: Verify Notion review criteria for auto selection and
per-tree hybrid representation.
DESIGN RATIONALE: Unit-level tree fixtures cover k histogram, budget cap,
guardrails and double precision; real models cover LightGBM/XGBoost/CatBoost.
EVIDENCE: Generated headers are compiled with g++ and compared to Python
predictions.
DEPENDENCIES: pytest, numpy, lightgbm, xgboost, catboost, sklearn.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import treemodel2cpp
from treemodel2cpp.core.auto_plan import (
    detect_avx2,
    plan_auto_from_trees,
)
from treemodel2cpp.core.ds_tree import predict_original_scalar
from treemodel2cpp.core.tree import TreeData
from treemodel2cpp.generators.oblivious_hybrid_generator import (
    ObliviousHybridGenerator,
)


def _chain_tree(tree_id: int, k: int, *, use_strict_lt: bool = False) -> TreeData:
    """Build a depth-k chain tree with exactly k unique (feature, threshold) splits."""
    if k <= 0:
        return TreeData(
            tree_id=tree_id,
            num_leaves=1,
            split_feature=[],
            threshold=[],
            left_child=[],
            right_child=[],
            leaf_value=[float(tree_id)],
            use_strict_lt=use_strict_lt,
        )
    left = [-i - 1 for i in range(k)]
    right = [i + 1 for i in range(k - 1)] + [-(k + 1)]
    return TreeData(
        tree_id=tree_id,
        num_leaves=k + 1,
        split_feature=[i for i in range(k)],
        threshold=[0.5 + i for i in range(k)],
        left_child=left,
        right_child=right,
        leaf_value=[float(tree_id * 100 + i) for i in range(k + 1)],
        use_strict_lt=use_strict_lt,
    )


def _complete_tree(tree_id: int, depth: int) -> TreeData:
    """Build a complete binary tree of given depth with unique splits per node."""
    n_nodes = (1 << depth) - 1
    left: list[int] = []
    right: list[int] = []
    splits: list[int] = []
    thresholds: list[float] = []
    for node in range(n_nodes):
        lc = 2 * node + 1
        rc = 2 * node + 2
        left.append(lc if lc < n_nodes else -(lc - n_nodes + 1))
        right.append(rc if rc < n_nodes else -(rc - n_nodes + 1))
        splits.append(node % 8)
        thresholds.append(0.25 + node * 0.5)
    return TreeData(
        tree_id=tree_id,
        num_leaves=1 << depth,
        split_feature=splits,
        threshold=thresholds,
        left_child=left,
        right_child=right,
        leaf_value=[float(i) for i in range(1 << depth)],
        use_strict_lt=False,
    )


def _cpp_f32(v: float) -> str:
    text = f"{float(v):.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


def _compile_and_check(
    tmp_path: Path,
    header: Path,
    samples: np.ndarray,
    expected: np.ndarray,
    *,
    namespace: str = "auto_test",
    float_type: str = "float",
    use_mavx2: bool = False,
    tolerance: float = 1e-4,
) -> None:
    n_samples, n_features = samples.shape
    flat_samples = ", ".join(_cpp_f32(v) for v in samples.ravel())
    flat_expected = ", ".join(_cpp_f32(v) for v in expected)
    ctype = "float" if float_type == "float" else "double"
    zero = "0.0f" if float_type == "float" else "0.0"
    suffix = "f" if float_type == "float" else ""
    caller = f"{namespace}::predict" if namespace else "predict"
    cpp = tmp_path / "main.cpp"
    cpp.write_text(
        f'''#include "{header}"
#include <cmath>
#include <cstdio>

static const {ctype} kSamples[{n_samples * n_features}] = {{{flat_samples}}};
static const {ctype} kExpected[{n_samples}] = {{{flat_expected}}};

int main() {{
    {ctype} max_err = {zero};
    for (int i = 0; i < {n_samples}; ++i) {{
        {ctype} p = {caller}(&kSamples[i * {n_features}], {n_features});
        max_err = std::fmax(max_err, std::fabs(p - kExpected[i]));
    }}
    std::printf("max_err=%.9g\\n", max_err);
    return max_err <= {tolerance:.9g}{suffix} ? 0 : 1;
}}
'''
    )
    exe = tmp_path / "main"
    flags = ["-std=c++17", "-O2"]
    if use_mavx2:
        flags.append("-mavx2")
    flags.append(str(cpp))
    result = subprocess.run(
        ["g++", *flags, "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr


def test_plan_all_lut_and_k_cap_from_budget() -> None:
    trees = [_chain_tree(i, 3) for i in range(4)]
    plan = plan_auto_from_trees(
        trees, memory_budget_bytes=256 * 1024, supports_avx2=True
    )
    assert plan.method == "oblivious_simd"
    assert plan.k_histogram == {3: 4}
    assert plan.k_cap == 12
    assert plan.lut_tree_indices == (0, 1, 2, 3)
    assert plan.lut_memory_bytes == 4 * 8 * 4
    assert plan.traversal_tree_indices == ()

    scalar_plan = plan_auto_from_trees(
        trees, memory_budget_bytes=256 * 1024, supports_avx2=False
    )
    assert scalar_plan.method == "oblivious_scalar"


def test_plan_k_cap_lowered_to_fit_budget() -> None:
    trees = [_chain_tree(i, k) for i, k in enumerate([1, 2, 3, 4])]
    # k<=3 bytes = (2+4+8)*4 = 56
    plan = plan_auto_from_trees(trees, memory_budget_bytes=56, supports_avx2=True)
    assert plan.method == "oblivious_hybrid"
    assert plan.k_cap == 3
    assert plan.lut_tree_indices == (0, 1, 2)
    assert plan.traversal_tree_indices == (3,)
    assert plan.lut_memory_bytes == 56
    assert plan.cumulative_lut_bytes(3) == (3, 56)
    assert plan.cumulative_lut_bytes(4) == (4, 120)
    assert plan.k_cumulative[2] == (2, 24)
    assert plan.k_cumulative[12] == (4, 120)
    assert plan.k_histogram == {1: 1, 2: 1, 3: 1, 4: 1}


def test_plan_soa_guardrails_and_fallback() -> None:
    complete = _complete_tree(0, 5)
    assert complete.get_oblivious_k() == 31
    plan = plan_auto_from_trees(
        [complete], memory_budget_bytes=256 * 1024, supports_avx2=True
    )
    assert plan.method == "soa"
    assert plan.max_depth == 5
    assert plan.fill_rate == pytest.approx(1.0)

    # Disable LUT cap to exercise fill-rate guardrail.
    sparse = _chain_tree(0, 5)
    low_fill = plan_auto_from_trees(
        [sparse],
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        k_cap_max=0,
    )
    assert low_fill.method == "branch_free"
    assert low_fill.fill_rate < 0.5

    tight_budget = plan_auto_from_trees(
        [complete], memory_budget_bytes=10, supports_avx2=True
    )
    assert tight_budget.method == "branch_free"
    assert tight_budget.estimated_soa_bytes > 10

    deep = plan_auto_from_trees(
        [_chain_tree(0, 21)], memory_budget_bytes=256 * 1024, supports_avx2=True
    )
    assert deep.method == "branch_free"


def test_hybrid_generator_prediction_consistency() -> None:
    trees = [
        _chain_tree(0, 1, use_strict_lt=False),
        _chain_tree(1, 2, use_strict_lt=False),
        _chain_tree(2, 13, use_strict_lt=False),
    ]
    rng = np.random.default_rng(7)
    samples = rng.normal(size=(30, 13)).astype(np.float32)
    # Inject exact thresholds to exercise boundary handling.
    samples[0, :] = 0.5
    samples[1, :] = 0.0
    samples[2, :] = 1e6
    expected = np.array(
        [0.5 + sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float32,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "hybrid.hpp"
        ObliviousHybridGenerator(
            namespace="hybrid_ns",
            base_score=0.5,
            use_strict_lt=False,
            supports_avx2=True,
        ).generate(trees, header)
        text = header.read_text()
        assert "N_LUT_TREES = 2;" in text
        assert "N_TRAVERSAL_TREES = 1;" in text
        assert "_tm2c_lut_k1" in text
        assert "_tm2c_lut_k2" in text
        assert "_tm2c_traversal" in text
        _compile_and_check(
            tmp,
            header,
            samples,
            expected,
            namespace="hybrid_ns",
            use_mavx2=True,
        )


def test_hybrid_generator_scalar_strict_lt_path() -> None:
    trees = [
        _chain_tree(0, 2, use_strict_lt=True),
        _chain_tree(1, 13, use_strict_lt=True),
    ]
    rng = np.random.default_rng(11)
    samples = rng.normal(size=(20, 13)).astype(np.float32)
    expected = np.array(
        [0.25 + sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float32,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "hybrid_scalar.hpp"
        ObliviousHybridGenerator(
            namespace="hybrid_scalar",
            base_score=0.25,
            use_strict_lt=True,
            supports_avx2=False,
        ).generate(trees, header)
        _compile_and_check(tmp, header, samples, expected, namespace="hybrid_scalar")


def test_auto_real_models_selection_and_consistency() -> None:
    from catboost import CatBoostClassifier
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    x_train, x_test, y_train, _ = train_test_split(
        X, y, test_size=100, random_state=42, stratify=y
    )
    samples = x_test[:20].astype(np.float32)

    model = CatBoostClassifier(
        iterations=50,
        depth=5,
        learning_rate=0.1,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train)
    static_plan = treemodel2cpp.analyze_auto_selection(model, measure=False)
    assert static_plan.method in ("oblivious_simd", "oblivious_scalar")
    assert static_plan.k_histogram == {5: 50}
    assert static_plan.lut_memory_bytes == 50 * (1 << 5) * 4

    plan = treemodel2cpp.analyze_auto_selection(model)
    feasible = {
        "branch_free",
        "soa",
        "oblivious_simd",
        "oblivious_scalar",
        "oblivious_hybrid",
    }
    assert plan.method in feasible
    expected = model.predict(samples, prediction_type="RawFormulaVal")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "catboost_auto.hpp"
        treemodel2cpp.gen_header(
            model,
            save_path=header,
            namespace="auto_test",
            method="auto",
        )
        assert treemodel2cpp.select_method(model) == plan.method
        _compile_and_check(
            tmp,
            header,
            samples,
            np.asarray(expected, dtype=np.float32),
            namespace="auto_test",
            use_mavx2=plan.supports_avx2,
        )


def test_auto_lightgbm_hybrid_real_model() -> None:
    import lightgbm as lgb
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    x_train, x_test, y_train, _ = train_test_split(
        X, y, test_size=100, random_state=42, stratify=y
    )
    samples = x_test[20:40].astype(np.float32)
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
        num_boost_round=50,
    )
    static_plan = treemodel2cpp.analyze_auto_selection(model, measure=False)
    assert static_plan.method == "oblivious_hybrid"
    assert static_plan.k_cap == 12
    assert len(static_plan.lut_tree_indices) == 2
    assert len(static_plan.traversal_tree_indices) == 48
    assert static_plan.lut_memory_bytes == ((1 << 7) + (1 << 11)) * 4
    assert static_plan.fill_rate < 0.5
    assert static_plan.max_depth > 12

    plan = treemodel2cpp.analyze_auto_selection(model)
    assert plan.method in ("branch_free", "oblivious_hybrid")

    expected = model.predict(samples, raw_score=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "lgb_auto.hpp"
        treemodel2cpp.gen_header(
            model,
            save_path=header,
            namespace="auto_test",
            method="auto",
        )
        _compile_and_check(
            tmp,
            header,
            samples,
            np.asarray(expected, dtype=np.float32),
            namespace="auto_test",
            use_mavx2=detect_avx2(),
        )


def test_auto_xgboost_base_score_path() -> None:
    import xgboost as xgb
    from packaging.version import Version

    if Version(xgb.__version__) < Version("2.0.0"):
        pytest.skip("xgboost>=2.0 required for NumPy 2.x")

    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(100, 10)).astype(np.float32)
    y_train = rng.normal(size=100).astype(np.float32)
    dtrain = xgb.DMatrix(x_train, label=y_train)
    model = xgb.train(
        {
            "objective": "reg:squarederror",
            "max_depth": 3,
            "eta": 0.3,
            "seed": 42,
            "nthread": 1,
        },
        dtrain,
        num_boost_round=30,
    )
    static_plan = treemodel2cpp.analyze_auto_selection(model, measure=False)
    assert static_plan.method in ("oblivious_simd", "oblivious_scalar")
    assert static_plan.k_histogram
    plan = treemodel2cpp.analyze_auto_selection(model)
    assert plan.method in (
        "branch_free",
        "soa",
        "oblivious_simd",
        "oblivious_scalar",
    )
    samples = rng.normal(size=(20, 10)).astype(np.float32)
    expected = model.predict(xgb.DMatrix(samples), output_margin=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "xgb_auto.hpp"
        treemodel2cpp.gen_header(
            model,
            save_path=header,
            namespace="auto_test",
            method="auto",
        )
        _compile_and_check(
            tmp,
            header,
            samples,
            np.asarray(expected, dtype=np.float32),
            namespace="auto_test",
            use_mavx2=plan.supports_avx2,
        )


def test_hybrid_without_namespace_compiles() -> None:
    trees = [
        _chain_tree(0, 2, use_strict_lt=False),
        _chain_tree(1, 13, use_strict_lt=False),
    ]
    rng = np.random.default_rng(5)
    samples = rng.normal(size=(12, 13)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float32,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "hybrid_global.hpp"
        ObliviousHybridGenerator(supports_avx2=True).generate(trees, header)
        _compile_and_check(tmp, header, samples, expected, namespace="", use_mavx2=True)


def test_plan_double_disables_simd_and_compiles() -> None:
    trees = [
        _chain_tree(0, 2, use_strict_lt=True),
        _chain_tree(1, 13, use_strict_lt=True),
    ]
    plan = plan_auto_from_trees(
        trees, float_type="double", memory_budget_bytes=256 * 1024, supports_avx2=True
    )
    assert plan.simd_enabled is False
    assert plan.method == "oblivious_hybrid"
    assert plan.lut_memory_bytes == (1 << 2) * 8

    rng = np.random.default_rng(9)
    samples = rng.normal(size=(10, 13)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float64,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "hybrid_double.hpp"
        ObliviousHybridGenerator(
            namespace="hybrid_double",
            float_type="double",
            use_strict_lt=True,
            supports_avx2=True,
        ).generate(trees, header)
        text = header.read_text()
        assert "#include <immintrin.h>" not in text
        _compile_and_check(
            tmp,
            header,
            samples,
            expected,
            namespace="hybrid_double",
            float_type="double",
            use_mavx2=False,
        )


def test_auto_explicit_method_overrides_build_time_benchmark() -> None:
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
    samples = x_test[:10].astype(np.float32)
    expected = np.asarray(model.predict(samples, raw_score=True), dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        header = tmp / "explicit.hpp"
        treemodel2cpp.gen_header(
            model,
            save_path=header,
            namespace="explicit_test",
            method="oblivious_hybrid",
        )
        text = header.read_text()
        assert "N_LUT_TREES" in text
        _compile_and_check(
            tmp,
            header,
            samples,
            expected,
            namespace="explicit_test",
            use_mavx2=detect_avx2(),
        )


def test_build_time_benchmark_is_cached_and_stable() -> None:
    from catboost import CatBoostClassifier
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    x_train, _, y_train, _ = train_test_split(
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
    assert static_plan.method == "oblivious_simd"
    first = treemodel2cpp.select_method(model)
    second = treemodel2cpp.select_method(model)
    assert first == second
    assert first in ("branch_free", "soa", "oblivious_simd", "oblivious_scalar")
