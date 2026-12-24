"""Regression tests for comparison semantics and oblivious conversion."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import treemodel2cpp  # noqa: E402
from treemodel2cpp.core.ds_tree import predict_original_scalar  # noqa: E402
from treemodel2cpp.core.tree import TreeData  # noqa: E402
from treemodel2cpp.generators.soa_nopad_generator import SoaNoPadGenerator  # noqa: E402


def test_to_oblivious_full_path_close_same_feature_thresholds() -> None:
    """Same feature with thresholds closer than 1e-3 must stay exact."""
    tree = TreeData(
        tree_id=0,
        num_leaves=4,
        split_feature=[0, 0, 1],
        threshold=[0.136, 0.1355, 0.5],
        left_child=[1, -1, -3],
        right_child=[2, -2, -4],
        leaf_value=[10.0, 20.0, 30.0, 40.0],
        use_strict_lt=False,
    )
    oblivious = tree.to_oblivious_full_path()

    for x0 in [0.134, 0.1352, 0.1358, 0.136, 0.137]:
        for x1 in [0.4, 0.5, 0.6]:
            sample = [x0, x1]
            original = predict_original_scalar(tree, sample)
            idx = 0
            for d, (feat, th) in enumerate(
                zip(oblivious.feature_ids, oblivious.thresholds)
            ):
                if sample[feat] > th:
                    idx |= 1 << d
            assert oblivious.leaf_values[idx] == original


def _make_depth2_tree(tree_id: int) -> TreeData:
    base = float(tree_id)
    return TreeData(
        tree_id=tree_id,
        num_leaves=4,
        split_feature=[0, 1, 1],
        threshold=[0.5, 0.25, 0.75],
        left_child=[1, -1, -3],
        right_child=[2, -2, -4],
        leaf_value=[base, base + 10.0, base + 20.0, base + 30.0],
        use_strict_lt=False,
    )


def test_soa_scalar_tail_matches_reference() -> None:
    """Tail trees (n_trees % 8) must use the right go-right comparison."""
    trees = [_make_depth2_tree(i) for i in range(9)]
    samples = [
        [0.4, 0.2],
        [0.5, 0.25],
        [0.6, 0.3],
        [0.4, 0.75],
        [0.6, 0.8],
    ]
    expected = [
        sum(predict_original_scalar(tree, sample) for tree in trees)
        for sample in samples
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        header = tmpdir_path / "soa_tail.hpp"
        SoaNoPadGenerator(namespace="tail_test", use_strict_lt=False).generate(
            trees, header
        )

        def cpp_f32(v: float) -> str:
            text = f"{float(v):.9g}"
            if "." not in text and "e" not in text and "E" not in text:
                text += ".0"
            return f"{text}f"

        samples_flat = ", ".join(cpp_f32(v) for row in samples for v in row)
        expected_str = ", ".join(cpp_f32(v) for v in expected)
        cpp = tmpdir_path / "main.cpp"
        cpp.write_text(
            f'''#include "{header}"
#include <cmath>
#include <cstdio>

static const float kSamples[] = {{{samples_flat}}};
static const float kExpected[] = {{{expected_str}}};

int main() {{
    float max_err = 0.0f;
    for (int i = 0; i < {len(samples)}; ++i) {{
        float p = tail_test::predict(&kSamples[i * 2], 2);
        max_err = std::fmax(max_err, std::fabs(p - kExpected[i]));
    }}
    std::printf("max_err=%.9g\\n", max_err);
    return max_err <= 1e-4f ? 0 : 1;
}}
'''
        )
        exe = tmpdir_path / "main"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-mavx2",
                str(cpp),
                "-o",
                str(exe),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        result = subprocess.run(
            [str(exe)], check=True, capture_output=True, text=True, timeout=30
        )
        assert "max_err=" in result.stdout


def test_catboost_boundary_uses_le_and_operators() -> None:
    """CatBoost uses <= on borders; generated methods must honor that."""
    from catboost import CatBoostRegressor
    from treemodel2cpp.core.parser import ModelParser

    x_train = np.array([[0.0], [1.0], [0.0], [1.0]], dtype=np.float32)
    y_train = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    model = CatBoostRegressor(
        iterations=1,
        depth=1,
        learning_rate=0.1,
        random_seed=0,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train)

    border_sample = np.array([[0.5]], dtype=np.float32)
    py_pred = float(model.predict(border_sample, prediction_type="RawFormulaVal")[0])

    parser = ModelParser()
    trees = parser.parse(model)
    assert all(not tree.use_strict_lt for tree in trees)
    cpp_pred = parser.base_score + sum(
        predict_original_scalar(tree, [0.5]) for tree in trees
    )
    assert abs(cpp_pred - py_pred) < 1e-6

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        soa_header = tmpdir_path / "catboost_soa.hpp"
        treemodel2cpp.gen_header(
            model, save_path=soa_header, namespace="cat_test", method="soa"
        )
        soa_text = soa_header.read_text()
        assert "_CMP_GT_OS" in soa_text
        assert "_CMP_GE_OS" not in soa_text

        oblivious_header = tmpdir_path / "catboost_obl.hpp"
        treemodel2cpp.gen_header(
            model,
            save_path=oblivious_header,
            namespace="cat_test",
            method="oblivious_scalar",
        )
        oblivious_text = oblivious_header.read_text()
        assert " > th[" in oblivious_text
        assert " >= th[" not in oblivious_text
