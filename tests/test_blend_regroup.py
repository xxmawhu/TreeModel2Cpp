"""Tests for feature-affinity regrouping in blend SIMD generators.

DESIGN BACKGROUND: Productionize the E1 ``blend_regroup`` experiment
(pre-broadcast blend + feature-affinity regrouping) and verify it keeps
predictions exact while reducing blend operations.
DESIGN RATIONALE: Test the regroup helper, both production methods
(oblivious_simd_blend_regroup and oblivious_hybrid_blend_regroup), and their
generated headers with 16 same-depth trees whose feature ranges repeat.
EVIDENCE: Compiled headers are compared against scalar reference predictions;
source blend-mask counts decrease after regrouping.
DEPENDENCIES: pytest, numpy, g++, treemodel2cpp generators.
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

from treemodel2cpp.core.auto_plan import detect_avx512
from treemodel2cpp.core.ds_tree import predict_original_scalar
from treemodel2cpp.core.regroup import affinity_regroup, blend_operations
from treemodel2cpp.core.tree import TreeData
from treemodel2cpp.generators.oblivious_hybrid_generator import (
    ObliviousHybridGenerator,
)
from treemodel2cpp.generators.oblivious_simd_generator import ObliviousSimdGenerator


def _grouped_layer_tree(
    tree_id: int, depth: int, *, strict_lt: bool = False
) -> TreeData:
    """Build symmetric tree whose per-depth feature repeats every 4 trees."""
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
        splits.append((tree_id % 4 + layer) % 4)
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


def _cpp_f32(v: float) -> str:
    text = f"{float(v):.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


_ISA_FLAGS = {
    "avx2": ["-mavx2"],
    "avx512": ["-mavx512f", "-mavx512vl"],
    "scalar": [],
}


def _compile_and_check(
    tmp_path: Path,
    header: Path,
    samples: np.ndarray,
    expected: np.ndarray,
    *,
    namespace: str,
    isa: str = "avx2",
) -> None:
    n_samples, n_features = samples.shape
    flat_samples = ", ".join(_cpp_f32(v) for v in samples.ravel())
    flat_expected = ", ".join(_cpp_f32(v) for v in expected)
    cpp = tmp_path / "main.cpp"
    cpp.write_text(
        f'''#include "{header}"
#include <cmath>
#include <cstdio>

static const float kSamples[] = {{{flat_samples}}};
static const float kExpected[] = {{{flat_expected}}};

int main() {{
    float max_err = 0.0f;
    for (int i = 0; i < {n_samples}; ++i) {{
        float p = {namespace}::predict(&kSamples[i * {n_features}], {n_features});
        max_err = std::fmax(max_err, std::fabs(p - kExpected[i]));
    }}
    std::printf("max_err=%.9g\\n", max_err);
    return max_err <= 1e-4f ? 0 : 1;
}}
'''
    )
    exe = tmp_path / "main"
    result = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            *_ISA_FLAGS[isa],
            str(cpp),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr


def test_affinity_regroup_reduces_blend_ops_and_preserves_items() -> None:
    features = [[tid % 4, (tid + 1) % 4, (tid + 2) % 4] for tid in range(16)]
    keys = list(range(len(features)))
    regrouped = affinity_regroup(keys, lambda i: features[i])
    assert sorted(regrouped) == keys
    assert blend_operations(features) == 18
    assert blend_operations([features[i] for i in regrouped]) == 6
    # Deterministic and idempotent on the regrouped ordering.
    again = affinity_regroup(regrouped, lambda i: features[i])
    assert again == regrouped


def test_oblivious_simd_blend_regroup_prediction_and_blends(tmp_path: Path) -> None:
    trees = [_grouped_layer_tree(i, 3) for i in range(16)]
    rng = np.random.default_rng(13)
    samples = rng.normal(size=(20, 4)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float32,
    )
    blend_header = tmp_path / "blend.hpp"
    regroup_header = tmp_path / "blend_regroup.hpp"
    ObliviousSimdGenerator(
        namespace="blend_test",
        feature_mode="blend",
        merge_identical=False,
    ).generate(trees, blend_header)
    ObliviousSimdGenerator(
        namespace="regroup_test",
        feature_mode="blend_regroup",
        merge_identical=False,
    ).generate(trees, regroup_header)
    blend_count = blend_header.read_text().count("_mm256_blendv_ps")
    regroup_count = regroup_header.read_text().count("_mm256_blendv_ps")
    assert regroup_count < blend_count
    _compile_and_check(
        tmp_path, regroup_header, samples, expected, namespace="regroup_test"
    )


@pytest.mark.parametrize("feature_mode", ["gather", "blend", "blend_regroup"])
def test_vector_leaf_accumulation_generated_and_exact(
    tmp_path: Path, feature_mode: str
) -> None:
    """Float32 SIMD groups accumulate leaf values in vector registers.

    Round-6 issue f7be802e/F7 verified that replacing 500 scalar ``vaddss``
    with one ``i32gather`` + ``vaddps`` per group removes the scalar add
    chain.  The generated header must use vector leaf gather/accumulate for
    float32 and keep the double scalar path for ``accum_double``.
    """
    trees = [_grouped_layer_tree(i, 3) for i in range(20)]
    rng = np.random.default_rng(29)
    samples = rng.normal(size=(20, 4)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float32,
    )
    header = tmp_path / f"vec_leaf_{feature_mode}.hpp"
    ObliviousSimdGenerator(
        namespace="vec_leaf",
        feature_mode=feature_mode,
        merge_identical=False,
    ).generate(trees, header)
    text = header.read_text()
    assert "_mm256_i32gather_ps(gl, offs, 4)" in text
    assert "_mm256_add_ps(accv, lv)" in text
    assert "_mm_hadd_ps" in text
    assert "gl[0 * 8 + ii[0]]" not in text
    _compile_and_check(tmp_path, header, samples, expected, namespace="vec_leaf")

    double_header = tmp_path / f"vec_leaf_double_{feature_mode}.hpp"
    ObliviousSimdGenerator(
        namespace="vec_leaf_double",
        feature_mode=feature_mode,
        accum_double=True,
        merge_identical=False,
    ).generate(trees, double_header)
    double_text = double_header.read_text()
    assert "inline double predict(" in double_text
    assert "_mm256_i32gather_ps(gl, offs, 4)" not in double_text
    assert "(double)gl[" in double_text


def test_oblivious_simd_blend_regroup_mixed_depth(tmp_path: Path) -> None:
    trees = [_grouped_layer_tree(i, 3) for i in range(9)]
    trees.append(_grouped_layer_tree(9, 2))
    rng = np.random.default_rng(19)
    samples = rng.normal(size=(20, 4)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float32,
    )
    header = tmp_path / "mixed_depth.hpp"
    ObliviousSimdGenerator(
        namespace="mixed_depth_test", feature_mode="blend_regroup"
    ).generate(trees, header)
    _compile_and_check(
        tmp_path,
        header,
        samples,
        expected,
        namespace="mixed_depth_test",
    )


def test_avx512_blend_regroup_header_compiles(tmp_path: Path) -> None:
    trees = [_grouped_layer_tree(i, 3) for i in range(16)]
    header = tmp_path / "avx512_regroup.hpp"
    ObliviousSimdGenerator(
        namespace="avx512_test",
        feature_mode="blend_regroup",
        simd_isa="avx512",
        merge_identical=False,
    ).generate(trees, header)
    text = header.read_text()
    assert "__m512" in text
    assert "_mm512_mask_blend_ps" in text
    assert "_mm512_i32gather_ps(offs, gl, 4)" in text
    assert "_mm512_reduce_add_ps(accv)" in text
    assert "AVX-512F 16-lane" in text
    result = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            *_ISA_FLAGS["avx512"],
            "-x",
            "c++",
            "-fsyntax-only",
            str(header),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    not detect_avx512(), reason="AVX-512F runtime verification requires AVX-512 CPU"
)
@pytest.mark.parametrize("feature_mode", ["gather", "blend", "blend_regroup"])
def test_avx512_prediction_matches_scalar(tmp_path: Path, feature_mode: str) -> None:
    trees = [_grouped_layer_tree(i, 3) for i in range(20)]
    rng = np.random.default_rng(23)
    samples = rng.normal(size=(20, 4)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float32,
    )
    header = tmp_path / f"avx512_{feature_mode}.hpp"
    ObliviousSimdGenerator(
        namespace="avx512_run",
        feature_mode=feature_mode,
        simd_isa="avx512",
    ).generate(trees, header)
    _compile_and_check(
        tmp_path,
        header,
        samples,
        expected,
        namespace="avx512_run",
        isa="avx512",
    )


def test_oblivious_hybrid_blend_regroup_prediction(tmp_path: Path) -> None:
    trees = [_grouped_layer_tree(i, 3) for i in range(16)]
    # Add a deeper tree to force per-k hybrid grouping.
    trees.append(_grouped_layer_tree(16, 13))
    rng = np.random.default_rng(17)
    samples = rng.normal(size=(20, 4)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float32,
    )
    header = tmp_path / "hybrid_regroup.hpp"
    ObliviousHybridGenerator(
        namespace="hybrid_regroup_test",
        supports_avx2=True,
        feature_mode="blend_regroup",
    ).generate(trees, header)
    _compile_and_check(
        tmp_path,
        header,
        samples,
        expected,
        namespace="hybrid_regroup_test",
    )
