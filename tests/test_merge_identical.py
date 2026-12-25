"""Tests for merging identical oblivious tree split structures.

DESIGN BACKGROUND: Round-7 issue c24217de showed that 500 CatBoost trees
fall into 281 equivalence classes by six-layer (feature, threshold), saving
219 trees (43.8%), above the 5% implementation threshold.  Merging adds the
leaf tables of structurally identical trees, changing only float32 summation
order.
DESIGN RATIONALE: Unit-test the key exactness on formatted thresholds and
feature indices, then compile generated scalar/SIMD headers and compare
predictions with the original unmerged scalar reference.
EVIDENCE: Merged headers evaluate fewer trees (N_TREES shrinks) and keep
max absolute prediction error below 1e-4.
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

from treemodel2cpp.core.ds_tree import predict_original_scalar
from treemodel2cpp.core.tree import ObliviousTreeData, TreeData
from treemodel2cpp.generators.oblivious_generator import (
    merge_identical_oblivious_trees,
)
from treemodel2cpp.generators.oblivious_scalar_generator import (
    ObliviousScalarGenerator,
)
from treemodel2cpp.generators.oblivious_hybrid_generator import (
    ObliviousHybridGenerator,
)
from treemodel2cpp.generators.oblivious_simd_generator import ObliviousSimdGenerator


def _symmetric_tree(
    tree_id: int,
    *,
    depth: int = 3,
    structure_id: int = 0,
    threshold_offset: float = 0.0,
    n_features: int = 6,
) -> TreeData:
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
        splits.append((structure_id + layer) % n_features)
        thresholds.append(0.25 + 0.5 * layer + 0.01 * structure_id + threshold_offset)
    return TreeData(
        tree_id=tree_id,
        num_leaves=1 << depth,
        split_feature=splits,
        threshold=thresholds,
        left_child=left,
        right_child=right,
        leaf_value=[float((tree_id + 1) * 0.001 * (i + 1)) for i in range(1 << depth)],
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
    namespace: str,
    isa_flags: list[str],
) -> None:
    n_samples, n_features = samples.shape
    flat_samples = ", ".join(_cpp_f32(v) for v in samples.ravel())
    flat_expected = ", ".join(_cpp_f32(v) for v in expected)
    cpp = tmp_path / f"main_{namespace}.cpp"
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
    exe = tmp_path / f"main_{namespace}"
    result = subprocess.run(
        ["g++", "-std=c++17", "-O2", *isa_flags, str(cpp), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr


def test_merge_identical_unit_sums_leaves_and_respects_thresholds() -> None:
    trees = [
        ObliviousTreeData(
            tree_id=0,
            depth=2,
            num_leaves_original=4,
            feature_ids=[0, 2],
            thresholds=[0.25, 0.75],
            leaf_values=[1.0, 2.0, 3.0, 4.0],
        ),
        ObliviousTreeData(
            tree_id=1,
            depth=2,
            num_leaves_original=4,
            feature_ids=[0, 2],
            thresholds=[0.25, 0.75],
            leaf_values=[10.0, 20.0, 30.0, 40.0],
        ),
        ObliviousTreeData(
            tree_id=2,
            depth=2,
            num_leaves_original=4,
            feature_ids=[0, 2],
            thresholds=[0.25, 0.5],
            leaf_values=[5.0, 6.0, 7.0, 8.0],
        ),
        ObliviousTreeData(
            tree_id=3,
            depth=2,
            num_leaves_original=4,
            feature_ids=[1, 2],
            thresholds=[0.25, 0.75],
            leaf_values=[9.0, 9.0, 9.0, 9.0],
        ),
    ]
    merged = merge_identical_oblivious_trees(trees)
    assert [t.tree_id for t in merged] == [0, 2, 3]
    assert merged[0].leaf_values == [11.0, 22.0, 33.0, 44.0]
    # Original inputs are not mutated.
    assert trees[0].leaf_values == [1.0, 2.0, 3.0, 4.0]
    # Empty input is a no-op.
    assert merge_identical_oblivious_trees([]) == []


@pytest.mark.parametrize(
    ("kind", "generator_cls", "extra", "isa_flags"),
    [
        ("scalar", ObliviousScalarGenerator, {}, []),
        (
            "simd_gather",
            ObliviousSimdGenerator,
            {"feature_mode": "gather"},
            ["-mavx2"],
        ),
        (
            "simd_blend_regroup",
            ObliviousSimdGenerator,
            {"feature_mode": "blend_regroup"},
            ["-mavx2"],
        ),
    ],
)
def test_generated_oblivious_header_merges_identical_structures_and_is_exact(
    tmp_path: Path,
    kind: str,
    generator_cls: type,
    extra: dict,
    isa_flags: list[str],
) -> None:
    # 32 trees: 16 distinct split structures, each duplicated twice.
    trees = [_symmetric_tree(tid, structure_id=tid % 16) for tid in range(32)]
    rng = np.random.default_rng(7)
    samples = rng.normal(size=(24, 6)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float64,
    )

    merged_header = tmp_path / f"merged_{kind}.hpp"
    generator_cls(
        namespace=f"merged_{kind}",
        merge_identical=True,
        **extra,
    ).generate(trees, merged_header)
    merged_text = merged_header.read_text()
    assert "static constexpr int N_TREES = 16;" in merged_text
    if kind != "scalar":
        assert "static constexpr int NG = 2;" in merged_text

    unmerged_header = tmp_path / f"unmerged_{kind}.hpp"
    generator_cls(
        namespace=f"unmerged_{kind}",
        merge_identical=False,
        **extra,
    ).generate(trees, unmerged_header)
    assert "static constexpr int N_TREES = 32;" in unmerged_header.read_text()

    _compile_and_check(
        tmp_path,
        merged_header,
        samples,
        expected,
        namespace=f"merged_{kind}",
        isa_flags=isa_flags,
    )


def test_hybrid_generator_forwards_merge_identical(tmp_path: Path) -> None:
    trees = [_symmetric_tree(tid, structure_id=tid % 16) for tid in range(32)]
    rng = np.random.default_rng(11)
    samples = rng.normal(size=(16, 6)).astype(np.float32)
    expected = np.array(
        [sum(predict_original_scalar(t, row) for t in trees) for row in samples],
        dtype=np.float64,
    )
    header = tmp_path / "merged_hybrid.hpp"
    ObliviousHybridGenerator(
        namespace="merged_hybrid",
        feature_mode="blend_regroup",
        simd_isa="avx2",
        supports_avx2=True,
        supports_avx512=False,
        memory_budget_bytes=1 << 20,
        merge_identical=True,
    ).generate(trees, header)
    text = header.read_text()
    # Hybrid keeps the original tree count at the top level for amortization,
    # while its LUT sub-header reports the merged tree count (16).
    assert text.count("static constexpr int N_TREES = 16;") == 1
    _compile_and_check(
        tmp_path,
        header,
        samples,
        expected,
        namespace="merged_hybrid",
        isa_flags=["-mavx2"],
    )


def test_merge_identical_distinguishes_threshold_offsets() -> None:
    trees = [
        _symmetric_tree(0, structure_id=0, threshold_offset=0.0),
        _symmetric_tree(1, structure_id=0, threshold_offset=0.0),
        _symmetric_tree(2, structure_id=0, threshold_offset=0.125),
    ]
    header = _TMP_DIR / "merge_threshold_offsets.hpp"
    ObliviousScalarGenerator(namespace="th_off").generate(trees, header)
    text = header.read_text()
    assert "static constexpr int N_TREES = 2;" in text
