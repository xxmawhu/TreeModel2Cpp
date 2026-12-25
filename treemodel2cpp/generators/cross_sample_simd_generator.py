"""Cross-sample SIMD C++ generator (AVX2 8-lane / AVX-512 16-lane).

DESIGN BACKGROUND:
    E4 measured that vectorizing across *samples* (rather than across trees)
    amortizes feature/threshold supply and leaf-table addressing over a batch.
    On AWS Ice Lake the 16-sample AVX-512 path was slower than the 8-sample
    AVX2 path at depth 6 for batches >= 16 (7%~11% slower), but faster by
    1.42~1.54x at depth 10 for batches >= 16.  The experiment generator was
    not exposed through the package API, so this module productizes it as the
    opt-in ``method="cross_sample_simd"``.

DESIGN RATIONALE:
    Each input tree is converted with the exact oblivious full-path mapping
    (``TreeData.to_oblivious``), which keeps variable tree depths exact without
    padding the forest to one common depth.  Per-tree offsets index flattened
    feature/threshold arrays and concatenated leaf tables.  Generated headers
    expose:
      - ``predict(const float*, size_t)`` for compatibility with the existing
        single-sample API and ``build_so`` wrapper;
      - ``predict_batch_cols(const float* cols, int stride, int start,
        int n_samples, float* out)`` for column-major batch inference where
        sample ``s`` feature ``f`` is ``cols[f * stride + start + s]``.
    AVX2 uses 8 samples per vector (``_mm256_*``) and AVX-512 uses 16 samples
    (``_mm512_*``).  Tail samples fall back to the scalar loop.  Only float32
    is supported because the vector lanes hold 32-bit floats; ``accum_double``
    is rejected explicitly rather than silently changing accumulation order.

EVIDENCE:
    Correctness is checked in tests/test_cross_sample_simd.py against scalar
    reference predictions (including mixed depths, strict_lt, offsets and tail
    samples).  Performance evidence and the conservative eligibility gate
    (AVX-512, max_depth >= 10, batch >= 16) are documented in
    docs/OPTIMIZATION_HISTORY_AND_LIMITS.md and core/auto_plan.py.

DEPENDENCIES:
    Standard library only; ``core.tree`` helpers.
"""

from __future__ import annotations

from pathlib import Path

from ..core.tree import TreeData, _fmt_float, _fmt_threshold
from ..core.generator import Generator

_SIMD_LANES = {"avx2": 8, "avx512": 16}


def _ff(v: float) -> str:
    return _fmt_float(v, "f")


class CrossSampleSimdGenerator(Generator):
    """Generate cross-sample SIMD oblivious inference C++ headers.

    ALGORITHM:
        Convert each tree to oblivious LUT form, flatten per-tree feature and
        threshold layers, and evaluate 8 (AVX2) or 16 (AVX-512) samples in
        parallel.  Every lane evaluates the same tree, layer and threshold;
        only the feature values differ per sample.
    RATIONALE:
        Keep the cross-sample path opt-in because measured gains depend on
        depth and batch size (Ice Lake: depth 6 slower, depth 10 faster).
    EDGE CASES:
        ``float_type != "float"``, ``accum_double=True``, or a tree requiring
        oblivious depth above ``max_k`` raise ``ValueError``.
    """

    def __init__(
        self,
        *,
        namespace: str | None = None,
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        simd_isa: str = "avx2",
        max_k: int = 20,
        accum_double: bool = False,
        float_type: str = "float",
    ) -> None:
        if simd_isa not in _SIMD_LANES:
            raise ValueError(
                f"Invalid simd_isa: '{simd_isa}'. Expected 'avx2' or 'avx512'"
            )
        if float_type != "float":
            raise ValueError(
                "CrossSampleSimdGenerator requires float_type='float' "
                "(SIMD lanes hold 32-bit floats)"
            )
        if accum_double:
            raise ValueError(
                "method='cross_sample_simd' does not support accum_double=True; "
                "use method='oblivious_simd' or 'branch_free' for double accumulation"
            )
        if max_k < 1:
            raise ValueError(f"max_k must be >= 1, got {max_k}")
        self.namespace = namespace
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt
        self.simd_isa = simd_isa
        self.lanes = _SIMD_LANES[simd_isa]
        self.max_k = max_k
        self.accum_double = accum_double
        self.float_type = float_type

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        if not trees:
            raise ValueError("No trees found in model")
        content = self._build_header(trees)
        self._write_file(content, output_path)

    def _build_header(self, trees: list[TreeData]) -> str:
        obl_trees = [tree.to_oblivious(max_k=self.max_k) for tree in trees]
        n_trees = len(obl_trees)
        depths = [t.depth for t in obl_trees]
        max_depth = max(depths)
        max_feat = max(
            (fi for t in obl_trees for fi in t.feature_ids),
            default=0,
        )
        fi_type = (
            "uint8_t"
            if max_feat <= 255
            else ("uint16_t" if max_feat <= 65535 else "int32_t")
        )

        tree_off: list[int] = []
        tree_depth: list[int] = []
        lv_off: list[int] = []
        fi_flat: list[int] = []
        th_flat: list[float] = []
        lv_flat: list[float] = []
        for t in obl_trees:
            tree_off.append(len(fi_flat))
            tree_depth.append(t.depth)
            lv_off.append(len(lv_flat))
            fi_flat.extend(int(v) for v in t.feature_ids)
            th_flat.extend(float(v) for v in t.thresholds)
            lv_flat.extend(float(v) for v in t.leaf_values)

        if not fi_flat:
            fi_flat = [0]
            th_flat = [0.5]
        fi_str = ", ".join(str(v) for v in fi_flat)
        th_str = ", ".join(
            _fmt_threshold(v, self.use_strict_lt, "float") for v in th_flat
        )
        lv_str = ", ".join(_ff(v) for v in lv_flat)
        base = _ff(self.base_score) if self.base_score != 0.0 else "0.0f"
        simd_cmp = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp = ">=" if self.use_strict_lt else ">"
        is_avx512 = self.simd_isa == "avx512"
        isa_label = "AVX-512F 16-lane" if is_avx512 else "AVX2 8-lane"
        flag_label = "-mavx512f -mavx512vl" if is_avx512 else "-mavx2"

        lines: list[str] = [
            "#pragma once",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <immintrin.h>",
            "",
        ]
        ns = self.namespace
        if ns:
            lines.extend([f"namespace {ns} {{", ""])

        lines.extend(
            [
                f"static constexpr int N_TREES = {n_trees};",
                f"static constexpr int MAX_DEPTH = {max_depth};",
                f"static constexpr int LANES = {self.lanes};",
                f"static const int32_t tree_off[N_TREES] = "
                f"{{{', '.join(map(str, tree_off))}}};",
                f"static const int32_t tree_depth[N_TREES] = "
                f"{{{', '.join(map(str, tree_depth))}}};",
                f"static const int32_t lv_off[N_TREES] = "
                f"{{{', '.join(map(str, lv_off))}}};",
                f"static const {fi_type} fi[{len(fi_flat)}] = {{{fi_str}}};",
                f"static const float th[{len(th_flat)}] = {{{th_str}}};",
                f"static const float lv[{len(lv_flat)}] = {{{lv_str}}};",
                "",
                "/**",
                " * Single sample prediction (row-major feature pointer).",
                " * Thread-safe; matches the single-sample API of other methods.",
                " */",
                "inline float predict(const float* fv, size_t n_features) {",
                "    (void)n_features;",
                f"    float total = {base};",
                "    for (int t = 0; t < N_TREES; ++t) {",
                "        const int32_t off = tree_off[t];",
                "        const int32_t depth = tree_depth[t];",
                "        int32_t idx = 0;",
                "        for (int d = 0; d < depth; ++d)",
                f"            idx |= (fv[fi[off + d]] {scalar_cmp} th[off + d]) "
                "? (1 << d) : 0;",
                "        total += lv[lv_off[t] + idx];",
                "    }",
                "    return total;",
                "}",
                "",
                "/**",
                f" * Cross-sample batch prediction ({isa_label}, requires {flag_label}).",
                " * Column-major features: sample s feature f is",
                " * cols[f * stride + start + s]; out receives n_samples results.",
                " * Tail samples below the vector width use the scalar path.",
                " */",
                "inline void predict_batch_cols(",
                "    const float* cols,",
                "    int stride,",
                "    int start,",
                "    int n_samples,",
                "    float* out",
                ") {",
                "    int s = 0;",
            ]
        )

        if is_avx512:
            lines.extend(
                [
                    "    for (; s + LANES <= n_samples; s += LANES) {",
                    f"        __m512 acc = _mm512_set1_ps({base});",
                    "        for (int t = 0; t < N_TREES; ++t) {",
                    "            const int32_t off = tree_off[t];",
                    "            const int32_t depth = tree_depth[t];",
                    "            __m512i idx = _mm512_setzero_si512();",
                    "            for (int d = 0; d < depth; ++d) {",
                    "                const int f = fi[off + d];",
                    "                __m512 fvals = _mm512_loadu_ps(",
                    "                    cols + f * stride + start + s);",
                    "                __m512 tv = _mm512_set1_ps(th[off + d]);",
                    f"                __mmask16 m = _mm512_cmp_ps_mask("
                    f"fvals, tv, {simd_cmp});",
                    "                idx = _mm512_mask_add_epi32(",
                    "                    idx, m, idx,",
                    "                    _mm512_set1_epi32(1 << d));",
                    "            }",
                    "            __m512 leaf = _mm512_i32gather_ps(",
                    "                idx, lv + lv_off[t], 4);",
                    "            acc = _mm512_add_ps(acc, leaf);",
                    "        }",
                    "        _mm512_storeu_ps(out + s, acc);",
                    "    }",
                ]
            )
        else:
            lines.extend(
                [
                    "    for (; s + LANES <= n_samples; s += LANES) {",
                    f"        __m256 acc = _mm256_set1_ps({base});",
                    "        for (int t = 0; t < N_TREES; ++t) {",
                    "            const int32_t off = tree_off[t];",
                    "            const int32_t depth = tree_depth[t];",
                    "            __m256i idx = _mm256_setzero_si256();",
                    "            for (int d = 0; d < depth; ++d) {",
                    "                const int f = fi[off + d];",
                    "                __m256 fvals = _mm256_loadu_ps(",
                    "                    cols + f * stride + start + s);",
                    "                __m256 tv = _mm256_set1_ps(th[off + d]);",
                    f"                __m256 cmp = _mm256_cmp_ps(fvals, tv, {simd_cmp});",
                    "                __m256i bit = _mm256_and_si256(",
                    "                    _mm256_castps_si256(cmp),",
                    "                    _mm256_set1_epi32(1 << d));",
                    "                idx = _mm256_or_si256(idx, bit);",
                    "            }",
                    "            __m256 leaf = _mm256_i32gather_ps(",
                    "                lv + lv_off[t], idx, 4);",
                    "            acc = _mm256_add_ps(acc, leaf);",
                    "        }",
                    "        _mm256_storeu_ps(out + s, acc);",
                    "    }",
                ]
            )

        lines.extend(
            [
                "    for (; s < n_samples; ++s) {",
                f"        float total = {base};",
                "        for (int t = 0; t < N_TREES; ++t) {",
                "            const int32_t off = tree_off[t];",
                "            const int32_t depth = tree_depth[t];",
                "            int32_t idx = 0;",
                "            for (int d = 0; d < depth; ++d) {",
                "                const int f = fi[off + d];",
                f"                idx |= (cols[f * stride + start + s] "
                f"{scalar_cmp} th[off + d]) ? (1 << d) : 0;",
                "            }",
                "            total += lv[lv_off[t] + idx];",
                "        }",
                "        out[s] = total;",
                "    }",
                "}",
            ]
        )

        if ns:
            lines.extend(["", f"}}  // namespace {ns}"])
        return "\n".join(lines) + "\n"


__all__ = ["CrossSampleSimdGenerator"]
