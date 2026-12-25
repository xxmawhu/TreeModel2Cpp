"""Tests for SoA vector leaf accumulation (float32, accum_double=False)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

from treemodel2cpp.core.ds_tree import predict_original_scalar  # noqa: E402
from treemodel2cpp.core.tree import TreeData  # noqa: E402
from treemodel2cpp.generators.soa_nopad_generator import (  # noqa: E402
    SoaNoPadGenerator,
)


def _make_tree(
    tree_id: int, *, depth: int = 2, use_strict_lt: bool = False
) -> TreeData:
    rng = np.random.RandomState(100 + tree_id)
    n_internal = (1 << depth) - 1
    n_leaves = 1 << depth
    split_feature = [int(rng.randint(0, 4)) for _ in range(n_internal)]
    threshold = [float(rng.uniform(-1.0, 1.0)) for _ in range(n_internal)]
    # Build a complete binary tree explicitly (heap order, positive internal
    # child ids, negative leaf ids -1..-n_leaves).
    left_child = [0] * n_internal
    right_child = [0] * n_internal
    next_leaf = 0
    for node in range(n_internal):
        for side in ("left", "right"):
            child_heap = 2 * (node + 1) + (0 if side == "left" else 1)
            if child_heap < n_internal + 1:
                child = child_heap - 1
            else:
                child = -(next_leaf + 1)
                next_leaf += 1
            if side == "left":
                left_child[node] = child
            else:
                right_child[node] = child
    leaf_value = [float(rng.uniform(-2.0, 2.0)) for _ in range(n_leaves)]
    return TreeData(
        tree_id=tree_id,
        num_leaves=n_leaves,
        split_feature=split_feature,
        threshold=threshold,
        left_child=left_child,
        right_child=right_child,
        leaf_value=leaf_value,
        use_strict_lt=use_strict_lt,
    )


def _compile_many(header: Path, samples: np.ndarray, namespace: str) -> list[float]:
    tmp = header.parent
    cpp = tmp / f"main_{namespace}.cpp"
    exe = tmp / f"main_{namespace}"
    flat = ", ".join(f"{float(v):.9g}f" for v in samples.ravel())
    n_samples, n_features = samples.shape
    cpp.write_text(
        f'''#include "{header}"
#include <cstdio>

static const float kSamples[{n_samples * n_features}] = {{{flat}}};

int main() {{
    for (int i = 0; i < {n_samples}; ++i) {{
        std::printf("%.9g\\n",
                    static_cast<double>({namespace}::predict(
                        kSamples + i * {n_features}, {n_features})));
    }}
    return 0;
}}
'''
    )
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-mavx2", str(cpp), "-o", str(exe)],
        check=True,
    )
    return [float(x) for x in subprocess.check_output([str(exe)], text=True).split()]


@pytest.mark.parametrize("n_trees", [8, 9, 12, 17])
@pytest.mark.parametrize("use_strict_lt", [False, True])
@pytest.mark.parametrize("base_score", [0.0, 0.75])
def test_soa_vector_leaf_matches_reference(
    n_trees: int,
    use_strict_lt: bool,
    base_score: float,
    tmp_path: Path,
) -> None:
    trees = [
        _make_tree(i, depth=2, use_strict_lt=use_strict_lt) for i in range(n_trees)
    ]
    rng = np.random.RandomState(7)
    samples = rng.randn(12, 4).astype(np.float32)
    expected = np.array(
        [
            base_score + sum(predict_original_scalar(tree, sample) for tree in trees)
            for sample in samples
        ],
        dtype=np.float64,
    )

    header = tmp_path / f"soa_{n_trees}_{use_strict_lt}_{base_score}.hpp"
    SoaNoPadGenerator(
        namespace="soa_vec_test",
        use_strict_lt=use_strict_lt,
        base_score=base_score,
    ).generate(trees, header)
    got = np.array(_compile_many(header, samples, "soa_vec_test"))
    assert np.allclose(got, expected, rtol=1e-6, atol=2e-5)


def test_soa_vector_leaf_header_shape_and_dispatch(tmp_path: Path) -> None:
    trees = [_make_tree(i, depth=2) for i in range(17)]
    header = tmp_path / "shape.hpp"
    SoaNoPadGenerator(namespace="soa_shape").generate(trees, header)
    text = header.read_text()
    assert text.count("_mm256_i32gather_ps") == 1
    assert "_mm256_add_ps" in text
    assert "_mm_hadd_ps" in text
    assert "for (; t + 7 < N_TREES; t += 8)" in text
    assert "for (; t < N_TREES; t++)" in text
    assert "_mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)" in text
    assert "_mm256_set1_epi32(3)" in text

    # Compile and inspect object code: gather is emitted for the float path.
    cpp = tmp_path / "shape.cpp"
    cpp.write_text(
        f'#include "{header}"\nfloat run(const float* f) {{ return soa_shape::predict(f, 4); }}\n'
    )
    obj = tmp_path / "shape.o"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-mavx2", "-c", str(cpp), "-o", str(obj)],
        check=True,
    )
    asm = subprocess.check_output(["objdump", "-d", str(obj)], text=True)
    assert "vgatherdps" in asm


def test_soa_accum_double_keeps_scalar_leaf_sum(tmp_path: Path) -> None:
    trees = [_make_tree(i, depth=2) for i in range(17)]
    header = tmp_path / "acc_double.hpp"
    SoaNoPadGenerator(namespace="soa_acc_double", accum_double=True).generate(
        trees, header
    )
    text = header.read_text()
    assert "inline double predict(" in text
    assert "_mm256_i32gather_ps" not in text
    assert "static_cast<double>(lv[" in text

    cpp = tmp_path / "acc_double.cpp"
    cpp.write_text(
        f'#include "{header}"\ndouble run(const float* f) {{ return soa_acc_double::predict(f, 4); }}\n'
    )
    obj = tmp_path / "acc_double.o"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-mavx2", "-c", str(cpp), "-o", str(obj)],
        check=True,
    )
    asm = subprocess.check_output(["objdump", "-d", str(obj)], text=True)
    assert "vgatherdps" not in asm


def test_soa_double_leaves_keep_scalar_leaf_sum(tmp_path: Path) -> None:
    trees = [_make_tree(i, depth=2) for i in range(9)]
    header = tmp_path / "double_leaves.hpp"
    SoaNoPadGenerator(namespace="soa_dbl", float_type="double").generate(trees, header)
    text = header.read_text()
    assert "_mm256_i32gather_ps" not in text
    assert "sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];" in text
