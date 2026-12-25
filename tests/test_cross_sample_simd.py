"""Tests for the production cross-sample SIMD generator/method.

DESIGN BACKGROUND: Productize the E4 cross-sample AVX2/AVX-512 experiment as
``method="cross_sample_simd"`` with an explicit column-major batch API.
DESIGN RATIONALE: Cover generator semantics (mixed depths, strict comparison,
base_score and tail samples) and the public API/build_so integration.
EVIDENCE: Generated headers are compiled and compared with scalar reference
predictions; AVX-512 runtime checks are skipped on hosts without AVX-512.
DEPENDENCIES: pytest, numpy, lightgbm, g++, treemodel2cpp.
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

import treemodel2cpp
from treemodel2cpp.core.auto_plan import detect_avx2, detect_avx512
from treemodel2cpp.core.ds_tree import predict_original_scalar
from treemodel2cpp.core.tree import TreeData
from treemodel2cpp.generators.cross_sample_simd_generator import (
    CrossSampleSimdGenerator,
)


def _complete_tree(
    tree_id: int, depth: int, *, strict_lt: bool = False, base_feature: int = 0
) -> TreeData:
    if depth == 0:
        return TreeData(
            tree_id=tree_id,
            num_leaves=1,
            split_feature=[],
            threshold=[],
            left_child=[],
            right_child=[],
            leaf_value=[float(tree_id) + 0.5],
            use_strict_lt=strict_lt,
        )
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
        splits.append((base_feature + layer) % 6)
        thresholds.append(-1.5 + layer * 0.75 + (node % 3) * 0.1)
    return TreeData(
        tree_id=tree_id,
        num_leaves=1 << depth,
        split_feature=splits,
        threshold=thresholds,
        left_child=left,
        right_child=right,
        leaf_value=[float(tree_id * 10 + i) * 0.01 for i in range(1 << depth)],
        use_strict_lt=strict_lt,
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
    isa: str,
    base_score: float,
) -> None:
    n_samples, n_features = samples.shape
    cols = samples.T.copy()
    flat_cols = ", ".join(_cpp_f32(v) for v in cols.ravel())
    flat_rows = ", ".join(_cpp_f32(v) for v in samples.ravel())
    flat_expected = ", ".join(_cpp_f32(v) for v in expected)
    flags = {
        "avx2": ["-mavx2"],
        "avx512": ["-mavx512f", "-mavx512vl"],
    }[isa]
    cpp = tmp_path / f"main_{isa}.cpp"
    cpp.write_text(
        f'''#include "{header}"
#include <cmath>
#include <cstdio>
#include <initializer_list>

static const float kCols[] = {{{flat_cols}}};
static const float kRows[] = {{{flat_rows}}};
static const float kExpected[] = {{{flat_expected}}};

int main() {{
    float max_err = 0.0f;
    for (int n : {{1, 7, 8, 15, 16, 17, {n_samples}}}) {{
        if (n > {n_samples}) continue;
        float out[64];
        {namespace}::predict_batch_cols(kCols, {n_samples}, 0, n, out);
        for (int i = 0; i < n; ++i)
            max_err = std::fmax(max_err, std::fabs(out[i] - kExpected[i]));
    }}
    for (int i = 0; i < {n_samples}; ++i) {{
        float p = {namespace}::predict(&kRows[i * {n_features}], {n_features});
        max_err = std::fmax(max_err, std::fabs(p - kExpected[i]));
    }}
    std::printf("max_err=%.9g\\n", max_err);
    return max_err <= 1e-4f ? 0 : 1;
}}
'''
    )
    exe = tmp_path / f"main_{isa}"
    build = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            *flags,
            str(cpp),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("isa", ["avx2", "avx512"])
def test_cross_sample_header_prediction_and_tail(tmp_path: Path, isa: str) -> None:
    if isa == "avx2" and not detect_avx2():
        pytest.skip("AVX2 runtime verification requires an AVX2 CPU")
    if isa == "avx512" and not detect_avx512():
        pytest.skip("AVX-512 runtime verification requires an AVX-512 CPU")
    base_score = 0.125
    for strict_lt in (False, True):
        trees = [
            _complete_tree(0, 3, strict_lt=strict_lt),
            _complete_tree(1, 2, strict_lt=strict_lt, base_feature=1),
            _complete_tree(2, 0, strict_lt=strict_lt),
            _complete_tree(3, 1, strict_lt=strict_lt, base_feature=3),
        ]
        rng = np.random.default_rng(20261225 + int(strict_lt))
        samples = rng.uniform(-2.0, 2.0, size=(25, 6)).astype(np.float32)
        # Force exact threshold hits to verify <= vs < semantics.
        samples[0, :] = -1.5
        samples[1, :] = -0.75
        expected = np.array(
            [
                base_score + sum(float(predict_original_scalar(t, row)) for t in trees)
                for row in samples
            ],
            dtype=np.float32,
        )
        header = tmp_path / f"cross_{isa}_{int(strict_lt)}.hpp"
        CrossSampleSimdGenerator(
            namespace="xs_test",
            base_score=base_score,
            use_strict_lt=strict_lt,
            simd_isa=isa,
        ).generate(trees, header)
        text = header.read_text()
        assert "predict_batch_cols" in text
        if isa == "avx512":
            assert "__m512" in text
            assert "AVX-512F 16-lane" in text
        else:
            assert "__m256" in text
            assert "AVX2 8-lane" in text
        _compile_and_check(
            tmp_path,
            header,
            samples,
            expected,
            namespace="xs_test",
            isa=isa,
            base_score=base_score,
        )


def test_cross_sample_generator_rejects_unsupported_options(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="float_type"):
        CrossSampleSimdGenerator(float_type="double")
    with pytest.raises(ValueError, match="accum_double"):
        CrossSampleSimdGenerator(accum_double=True)
    with pytest.raises(ValueError, match="simd_isa"):
        CrossSampleSimdGenerator(simd_isa="scalar")
    with pytest.raises(ValueError, match="max_k"):
        CrossSampleSimdGenerator(max_k=0)


def test_cross_sample_public_api_validation(tmp_path: Path) -> None:
    import lightgbm as lgb

    assert "cross_sample_simd" in treemodel2cpp.SUPPORTED_METHODS
    np.random.seed(7)
    X = np.random.randn(80, 6)
    y = np.random.randn(80)
    model = lgb.train(
        {"objective": "regression", "num_leaves": 8, "verbose": -1, "num_threads": 1},
        lgb.Dataset(X, label=y),
        num_boost_round=3,
    )
    header = tmp_path / "lgb_xs.hpp"
    treemodel2cpp.gen_header(
        model,
        save_path=header,
        method="cross_sample_simd",
        target_isa="avx2",
        namespace="lgb_xs",
    )
    text = header.read_text()
    assert "predict_batch_cols" in text
    assert "static const" in text

    with pytest.raises(ValueError, match="SIMD target_isa"):
        treemodel2cpp.gen_header(
            model,
            save_path=tmp_path / "scalar.hpp",
            method="cross_sample_simd",
            target_isa="scalar",
        )
    with pytest.raises(ValueError, match="float_type"):
        treemodel2cpp.gen_header(
            model,
            save_path=tmp_path / "double.hpp",
            method="cross_sample_simd",
            float_type="double",
        )
    with pytest.raises(ValueError, match="accum_double"):
        treemodel2cpp.gen_header(
            model,
            save_path=tmp_path / "accum.hpp",
            method="cross_sample_simd",
            target_isa="avx2",
            accum_double=True,
        )
    with pytest.raises(ValueError, match="cstyle"):
        treemodel2cpp.gen_header(
            model,
            save_path=tmp_path / "c.hpp",
            method="cross_sample_simd",
            target_isa="avx2",
            cstyle=True,
        )


def test_cross_sample_build_so_exports_batch_api(tmp_path: Path) -> None:
    if not detect_avx2():
        pytest.skip("AVX2 runtime verification requires an AVX2 CPU")
    import lightgbm as lgb

    np.random.seed(11)
    X = np.random.randn(80, 6).astype(np.float64)
    y = np.random.randn(80)
    model = lgb.train(
        {"objective": "regression", "num_leaves": 8, "verbose": -1, "num_threads": 1},
        lgb.Dataset(X, label=y),
        num_boost_round=3,
    )
    so_path = tmp_path / "xs_model.so"
    treemodel2cpp.build_so(
        model,
        save_path=so_path,
        method="cross_sample_simd",
        target_isa="avx2",
    )
    lib = ctypes.CDLL(str(so_path))
    lib.predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.predict.restype = ctypes.c_float
    lib.predict_batch_cols.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.predict_batch_cols.restype = None

    samples = X[:21].astype(np.float32)
    cols = np.ascontiguousarray(samples.T)
    out = np.zeros(samples.shape[0], dtype=np.float32)
    lib.predict_batch_cols(
        cols.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(samples.shape[0]),
        ctypes.c_int(0),
        ctypes.c_int(samples.shape[0]),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    expected = model.predict(X[:21])
    assert np.max(np.abs(out - expected)) < 1e-4

    for i in range(samples.shape[0]):
        row = np.ascontiguousarray(samples[i])
        single = lib.predict(row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        assert abs(float(single) - float(out[i])) < 1e-4


def test_cross_sample_avx512_header_syntax_compiles(tmp_path: Path) -> None:
    trees = [
        _complete_tree(0, 3, strict_lt=True),
        _complete_tree(1, 2, strict_lt=True, base_feature=2),
    ]
    header = tmp_path / "xs_avx512_syntax.hpp"
    CrossSampleSimdGenerator(
        namespace="xs_syntax",
        base_score=1.5,
        use_strict_lt=True,
        simd_isa="avx512",
    ).generate(trees, header)
    result = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-mavx512f",
            "-mavx512vl",
            "-x",
            "c++",
            "-fsyntax-only",
            str(header),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_cross_sample_compile_hints_and_cli_choices() -> None:
    from treemodel2cpp.auto_method import get_compile_hints

    hints = get_compile_hints("cross_sample_simd", simd_isa="avx512")
    assert "-mavx512f" in hints and "-mavx512vl" in hints
    hints_avx2 = get_compile_hints("cross_sample_simd", simd_isa="avx2")
    assert "-mavx2" in hints_avx2
    assert "cross_sample_simd" in treemodel2cpp.SUPPORTED_METHODS
