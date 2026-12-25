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
    resolve_target_isa,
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
    use_avx512: bool = False,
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
    if use_avx512:
        flags.extend(["-mavx512f", "-mavx512vl"])
    elif use_mavx2:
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

    # Shallow sparse forests exempt the fill-rate floor and are guarded by
    # the padded leaf table (1 * 2^5 * 4 = 128 B <= 256 KiB budget).
    sparse = _chain_tree(0, 5)
    shallow_sparse = plan_auto_from_trees(
        [sparse],
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        k_cap_max=0,
    )
    assert shallow_sparse.method == "soa"
    assert shallow_sparse.fill_rate < 0.5
    assert shallow_sparse.estimated_soa_bytes < 256 * 1024

    # Deeper than 8 keeps the fill-rate floor and rejects sparse chains.
    deep_sparse = plan_auto_from_trees(
        [_chain_tree(0, 10)],
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        k_cap_max=0,
    )
    assert deep_sparse.method == "branch_free"
    assert deep_sparse.fill_rate < 0.5

    tight_budget = plan_auto_from_trees(
        [complete], memory_budget_bytes=10, supports_avx2=True
    )
    assert tight_budget.method == "branch_free"
    assert tight_budget.estimated_soa_bytes > 10

    deep = plan_auto_from_trees(
        [_chain_tree(0, 21)], memory_budget_bytes=256 * 1024, supports_avx2=True
    )
    assert deep.method == "branch_free"

    scalar_plan = plan_auto_from_trees(
        [complete], memory_budget_bytes=256 * 1024, supports_avx2=False
    )
    assert scalar_plan.method == "branch_free"

    # Scalar/double targets must never offer the AVX2-only soa candidate.
    from treemodel2cpp.core.auto_bench import feasible_candidates

    scalar_complete = plan_auto_from_trees(
        [_complete_tree(0, 5)],
        memory_budget_bytes=256 * 1024,
        supports_avx2=False,
        k_cap_max=0,
    )
    assert scalar_complete.method == "branch_free"
    assert "soa" not in feasible_candidates(scalar_complete)

    double_plan = plan_auto_from_trees(
        [complete],
        float_type="double",
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
    )
    assert double_plan.method == "branch_free"


def test_plan_depth6_low_fill_admits_soa_by_padded_leaf_budget() -> None:
    from treemodel2cpp.core.auto_bench import feasible_candidates

    # 500 depth-6 chains mirror XGBoost/LightGBM depth-6 shape: fill 7/64 is
    # far below 0.5 and estimated_soa_bytes (285,500 B) exceeds 256 KiB, but
    # the padded leaf table is 500 * 64 * 4 = 128,000 B <= 262,144 B.
    trees = [_chain_tree(i, 6) for i in range(500)]
    plan = plan_auto_from_trees(
        trees,
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        k_cap_max=0,
    )
    assert plan.method == "soa"
    assert plan.fill_rate < 0.5
    assert plan.estimated_soa_bytes > 256 * 1024
    assert "shallow depth<=8" in plan.reason
    assert "soa" in feasible_candidates(plan)

    # A shallow forest whose padded leaf table exceeds the budget is rejected.
    too_many = [_chain_tree(i, 6) for i in range(1100)]
    rejected = plan_auto_from_trees(
        too_many,
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        k_cap_max=0,
    )
    assert rejected.method == "branch_free"
    assert "soa" not in feasible_candidates(rejected)


def test_plan_mixed_k_all_lut_uses_hybrid_without_padding() -> None:
    from treemodel2cpp.core.auto_bench import feasible_candidates

    trees = [_chain_tree(i, k) for i, k in enumerate([1, 2, 6, 12])]
    # sum(2^k)*4 = 16,664 B fits, while naive padding to max k=12 needs 65,536 B.
    plan = plan_auto_from_trees(
        trees, memory_budget_bytes=32 * 1024, supports_avx2=True
    )
    # sum(2^k)*4 fits; naive SIMD padding to max k=12 would need 4*4096*4.
    assert plan.method == "oblivious_hybrid"
    assert len(plan.lut_tree_indices) == 4
    assert plan.lut_memory_bytes == sum((1 << k) * 4 for k in (1, 2, 6, 12))
    assert plan.padded_simd_lut_bytes == 4 * (1 << 12) * 4
    assert "per-k LUT groups" in plan.reason
    candidates = feasible_candidates(plan)
    assert "oblivious_hybrid" in candidates
    assert "oblivious_hybrid_blend_regroup" in candidates
    assert "oblivious_simd" not in candidates
    assert "oblivious_simd_blend_regroup" not in candidates

    # With a large enough budget, uniform-k forests still use SIMD.
    uniform = plan_auto_from_trees(
        [_chain_tree(i, 4) for i in range(4)],
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
    )
    assert uniform.method == "oblivious_simd"
    assert uniform.padded_simd_lut_bytes == uniform.lut_memory_bytes


def test_plan_target_isa_parameterization(monkeypatch: pytest.MonkeyPatch) -> None:
    trees = [_chain_tree(i, 4) for i in range(16)]
    avx2_plan = plan_auto_from_trees(
        trees,
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        supports_avx512=False,
    )
    assert avx2_plan.simd_enabled
    assert avx2_plan.simd_isa == "avx2"
    assert not avx2_plan.supports_avx512

    avx512_plan = plan_auto_from_trees(
        trees,
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        supports_avx512=True,
    )
    assert avx512_plan.simd_enabled
    assert avx512_plan.simd_isa == "avx512"
    assert avx512_plan.supports_avx512
    assert avx512_plan.method == "oblivious_simd"

    scalar_plan = plan_auto_from_trees(
        trees,
        memory_budget_bytes=256 * 1024,
        supports_avx2=False,
        supports_avx512=False,
    )
    assert not scalar_plan.simd_enabled
    assert scalar_plan.method == "oblivious_scalar"

    with pytest.raises(ValueError, match="incompatible"):
        plan_auto_from_trees(
            trees,
            supports_avx2=False,
            supports_avx512=True,
        )

    assert resolve_target_isa("auto") in ("avx2", "scalar")
    assert resolve_target_isa("avx2") == "avx2"
    assert resolve_target_isa("avx512") == "avx512"
    assert resolve_target_isa("scalar") == "scalar"
    with pytest.raises(ValueError, match="Invalid target_isa"):
        resolve_target_isa("sse2")

    # Auto uses 8-lane AVX2 even when AVX-512 is present: Ice Lake
    # measurements show 16-lane is slower for every tested model.
    from treemodel2cpp.core import auto_plan as auto_plan_mod

    monkeypatch.setattr(auto_plan_mod, "detect_avx2", lambda: True)
    monkeypatch.setattr(auto_plan_mod, "detect_avx512", lambda: True)
    assert resolve_target_isa("auto") == "avx2"
    auto_plan = plan_auto_from_trees(trees, memory_budget_bytes=256 * 1024)
    assert auto_plan.simd_isa == "avx2"
    assert not auto_plan.supports_avx512
    explicit_512 = plan_auto_from_trees(
        trees,
        memory_budget_bytes=256 * 1024,
        supports_avx512=True,
    )
    assert explicit_512.simd_isa == "avx512"
    assert explicit_512.supports_avx512


def test_plan_padded_simd_candidate_when_within_budget() -> None:
    from treemodel2cpp.core.auto_bench import feasible_candidates

    trees = [_chain_tree(0, 2), _chain_tree(1, 3)]
    plan = plan_auto_from_trees(trees, memory_budget_bytes=1024, supports_avx2=True)
    assert plan.padded_simd_lut_bytes == 2 * (1 << 3) * 4
    candidates = feasible_candidates(plan)
    assert "oblivious_simd" in candidates
    assert "oblivious_simd_blend_regroup" in candidates
    assert "oblivious_hybrid" in candidates
    assert "oblivious_hybrid_blend_regroup" in candidates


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
        "soa_dedup",
        "soa_dedup_blend",
        "oblivious_simd",
        "oblivious_scalar",
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_simd_blend_regroup",
        "oblivious_hybrid_blend_regroup",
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
            use_avx512=plan.supports_avx512,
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
    assert plan.method in (
        "branch_free",
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_hybrid_blend_regroup",
    )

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
            use_avx512=plan.supports_avx512,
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
    assert static_plan.method in (
        "oblivious_simd",
        "oblivious_scalar",
        "oblivious_hybrid",
        "branch_free",
    )
    assert static_plan.k_histogram
    plan = treemodel2cpp.analyze_auto_selection(model)
    assert plan.method in (
        "branch_free",
        "soa",
        "soa_dedup",
        "soa_dedup_blend",
        "oblivious_simd",
        "oblivious_scalar",
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_simd_blend_regroup",
        "oblivious_hybrid_blend_regroup",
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
            use_avx512=plan.supports_avx512,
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
    assert first in (
        "branch_free",
        "soa",
        "soa_dedup",
        "soa_dedup_blend",
        "oblivious_simd",
        "oblivious_scalar",
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_simd_blend_regroup",
        "oblivious_hybrid_blend_regroup",
    )


def _layer_tree(tree_id: int, depth: int, *, strict_lt: bool = False) -> TreeData:
    """Build a full binary tree where every node in a layer shares one condition."""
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
        layer = (node + 1).bit_length() - 1
        splits.append((tree_id + layer) % 4)
        thresholds.append(0.25 + layer * 0.5)
    return TreeData(
        tree_id=tree_id,
        num_leaves=1 << depth,
        split_feature=splits,
        threshold=thresholds,
        left_child=left,
        right_child=right,
        leaf_value=[float(tree_id * 10 + i) for i in range(1 << depth)],
        use_strict_lt=strict_lt,
    )


def test_plan_dedup_eligibility_and_candidates() -> None:
    from treemodel2cpp.core.auto_bench import feasible_candidates

    symmetric = [_layer_tree(i, 2) for i in range(9)]
    plan = plan_auto_from_trees(
        symmetric,
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        k_cap_max=0,
    )
    assert plan.dedup_eligible
    assert plan.d1_share == pytest.approx(1.0)
    assert plan.symmetry_score == pytest.approx(1.0)
    candidates = feasible_candidates(plan)
    assert "soa_dedup" in candidates
    assert "soa_dedup_blend" in candidates

    asymmetric = [_complete_tree(i, 3) for i in range(4)]
    bad_plan = plan_auto_from_trees(
        asymmetric,
        memory_budget_bytes=256 * 1024,
        supports_avx2=True,
        k_cap_max=0,
    )
    assert not bad_plan.dedup_eligible
    bad_candidates = feasible_candidates(bad_plan)
    assert "soa_dedup" not in bad_candidates
    assert "soa_dedup_blend" not in bad_candidates


@pytest.mark.parametrize("feature_mode", ["gather", "blend"])
@pytest.mark.parametrize("strict_lt", [False, True])
def test_soa_dedup_generator_prediction_consistency(
    feature_mode: str,
    strict_lt: bool,
    tmp_path: Path,
) -> None:
    from treemodel2cpp.generators.soa_dedup_generator import SoaDedupGenerator

    trees = [
        _layer_tree(0, 2, strict_lt=strict_lt),
        _layer_tree(1, 2, strict_lt=strict_lt),
        _layer_tree(2, 2, strict_lt=strict_lt),
        _layer_tree(3, 2, strict_lt=strict_lt),
        _long_tree(4, 2, strict_lt=strict_lt),
    ]
    rng = np.random.default_rng(11)
    samples = rng.normal(size=(25, 4)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float64,
    )
    header = tmp_path / f"dedup_{feature_mode}_{strict_lt}.hpp"
    SoaDedupGenerator(
        namespace="dedup_test",
        base_score=0.0,
        use_strict_lt=strict_lt,
        feature_mode=feature_mode,
    ).generate(trees, header)
    _compile_and_check(
        tmp_path,
        header,
        samples,
        expected.astype(np.float32),
        namespace="dedup_test",
        use_mavx2=True,
        tolerance=1e-3,
    )


def test_soa_dedup_generator_tail_and_single_split(tmp_path: Path) -> None:
    from treemodel2cpp.generators.soa_dedup_generator import SoaDedupGenerator

    trees = [_layer_tree(i, 1) for i in range(9)]
    header = tmp_path / "dedup_depth1.hpp"
    SoaDedupGenerator(namespace="dedup_one").generate(trees, header)
    samples = np.array(
        [
            [0.0, 0.1, 0.2, 0.3],
            [0.3, 0.0, 0.4, 0.2],
            [0.7, 0.5, 0.1, 0.4],
            [1.2, 0.9, 0.8, 0.7],
        ],
        dtype=np.float32,
    )
    expected = np.array(
        [
            sum(predict_original_scalar(t, row.tolist()) for t in trees)
            for row in samples
        ],
        dtype=np.float32,
    )
    _compile_and_check(
        tmp_path,
        header,
        samples,
        expected,
        namespace="dedup_one",
        use_mavx2=True,
        tolerance=1e-3,
    )


def _long_tree(tree_id: int, depth: int, *, strict_lt: bool = False) -> TreeData:
    """Build a tree whose last layer has distinct conditions across nodes."""
    tree = _layer_tree(tree_id, depth, strict_lt=strict_lt)
    if depth >= 2:
        base = (1 << (depth - 1)) - 1
        for node in range(base, len(tree.split_feature)):
            tree.split_feature[node] = (tree_id + node) % 4
            tree.threshold[node] = 0.1 + node * 0.17
    return tree
