"""Oblivious SIMD (AVX2 8-lane / AVX-512 16-lane) C++ code generator.

DESIGN BACKGROUND:
    E1/E3 and stage 7 showed that oblivious LUT inference is dominated by
    feature supply and dependency chains.  Pre-broadcast feature vectors plus
    compile-time masks avoid gathers, and feature-affinity regrouping reduces
    the number of distinct features per lane group at each depth.

DESIGN RATIONALE:
    ``simd_isa`` selects the native vector width: ``"avx2"`` uses 8 lanes
    (``__m256``) and ``"avx512"`` uses 16 lanes (``__m512``).  The AVX-512
    path uses AVX512F mask blends (``_mm512_mask_blend_ps``) and mask add
    (``_mm512_mask_add_epi32``) so 16 trees are evaluated per group without
    vector mask operands.  ``feature_mode`` chooses gather versus
    pre-broadcast blend, and ``blend_regroup`` greedily groups trees by
    per-depth feature affinity before flattening.

    For float32 without double accumulation, leaf lookups are accumulated in
    vector registers: one ``i32gather`` per tree group fetches all lane leaf
    values, ``addps`` accumulates them into a single vector accumulator, and
    one horizontal reduction is emitted after all groups.  This replaces one
    scalar leaf load plus one scalar ``vaddss`` per tree with vector work and
    removes the per-tree serial scalar add chain.  ``accum_double`` keeps the
    scalar double accumulation path so its precision contract is unchanged.

EVIDENCE:
    On AWS Ice Lake, compiling AVX2 blend code with AVX-512VL enabled lowers
    ``vblendvps`` to EVEX ``vblendmps {k}`` and cuts blend latency, while a
    16-lane AVX-512 path doubles lanes per group (see
    docs/OPTIMIZATION_HISTORY_AND_LIMITS.md stage 7).  On Zen3, CatBoost 500
    trees depth=6 with ``blend_regroup`` drops from 1.122 to 1.002 ns/tree
    (p50 median of three runs) with max absolute error 1.353e-6 and the
    instruction count falls from 4,140 to 2,447 (scalar ``vaddss`` from 500 to
    5); see docs/OPTIMIZATION_HISTORY_AND_LIMITS.md round 6.  Correctness is
    verified in tests/test_blend_regroup.py.
"""

from __future__ import annotations

from ..core.regroup import affinity_regroup
from ..core.tree import ObliviousTreeData, _fmt_threshold
from .oblivious_generator import ObliviousForestData, ObliviousGenerator

_SIMD_LANES = {"avx2": 8, "avx512": 16}


class ObliviousSimdGenerator(ObliviousGenerator):
    """Generate AVX2/AVX-512 SIMD C++ for oblivious tree ensembles.

    ALGORITHM: Pack ``lane_count`` trees per group; each depth level loads or
    blends pre-broadcast feature values, compares against thresholds, and
    accumulates the leaf index bit.  Remaining trees use scalar fallback.
    RATIONALE: ``simd_isa`` makes target vector width an explicit generator
    parameter; auto selection detects AVX2/AVX-512 and passes it through.
    EDGE CASES: ``feature_mode`` accepts gather/blend/blend_regroup;
    ``simd_isa`` accepts avx2/avx512; AVX-512 requires float32.

    Args:
        namespace: Optional C++ namespace.
        float_type: "float" or "double".
        max_k: Maximum oblivious depth accepted by conversion.
        base_score: Initial prediction value.
        use_strict_lt: XGBoost strict less-than semantics when True.
        accum_double: Accumulate leaf values in double.
        feature_mode: "gather", "blend", or "blend_regroup".
        simd_isa: "avx2" (8 lanes) or "avx512" (16 lanes).

    Raises:
        ValueError: If ``feature_mode`` or ``simd_isa`` is invalid, or AVX-512
            is requested with non-float storage.
    """

    def __init__(
        self,
        *,
        namespace: str | None = None,
        float_type: str = "float",
        max_k: int = 20,
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        accum_double: bool = False,
        feature_mode: str = "gather",
        simd_isa: str = "avx2",
        merge_identical: bool = True,
    ) -> None:
        if feature_mode not in ("gather", "blend", "blend_regroup"):
            raise ValueError(
                f"Invalid feature_mode: '{feature_mode}'. "
                "Expected 'gather', 'blend' or 'blend_regroup'"
            )
        if simd_isa not in _SIMD_LANES:
            raise ValueError(
                f"Invalid simd_isa: '{simd_isa}'. Expected 'avx2' or 'avx512'"
            )
        if simd_isa == "avx512" and float_type != "float":
            raise ValueError("simd_isa='avx512' requires float_type='float'")
        self.feature_mode = feature_mode
        self.simd_isa = simd_isa
        self.lane_count = _SIMD_LANES[simd_isa]
        super().__init__(
            namespace=namespace,
            float_type=float_type,
            max_k=max_k,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            accum_double=accum_double,
            merge_identical=merge_identical,
        )

    def _reorder_oblivious_trees(
        self, obl_trees: list[ObliviousTreeData]
    ) -> list[ObliviousTreeData]:
        """Regroup trees by feature affinity using flattened padded keys.

        ``flatten_oblivious_forest`` pads shallow trees to the forest-wide
        max depth by repeating their first feature at the high bits, so the
        affinity key must mirror that padding.  This keeps SIMD groups aligned
        even when depths are mixed; group size follows ``lane_count``.
        """
        if self.feature_mode != "blend_regroup":
            return obl_trees
        max_depth = max((t.depth for t in obl_trees), default=0)

        def _padded_key(tree: ObliviousTreeData) -> list[int]:
            pad = tree.feature_ids[0] if tree.feature_ids else 0
            if tree.depth >= max_depth:
                return list(tree.feature_ids)
            return list(tree.feature_ids) + [pad] * (max_depth - tree.depth)

        return affinity_regroup(obl_trees, _padded_key, group_size=self.lane_count)

    def _get_extra_includes(self) -> list[str]:
        return ["#include <vector>", "#include <immintrin.h>"]

    def _generate_data_arrays(self, data: ObliviousForestData) -> list[str]:
        """SIMD 版不使用基类的 fi/th/lv, 由 predict 函数内部生成 gfi/gth/glv."""
        return []

    @staticmethod
    def _leaf_offsets_expr(lanes: int, n_leaves: int) -> str:
        """Return the constant per-lane leaf-table offsets for a tree group."""
        vals = ", ".join(str(lane * n_leaves) for lane in range(lanes))
        return f"_mm{lanes * 32}_setr_epi32({vals})"

    def _append_vector_leaf_accum(
        self, lines: list[str], g_expr: str, n_leaves: int, lanes: int
    ) -> None:
        """Emit one vector gather plus vector accumulate for a tree group.

        ``glv`` is lane-major per group (``lane * n_leaves + leaf_index``),
        so gather offsets are ``idx + [0, n_leaves, ..., (lanes-1)*n_leaves]``.
        """
        if lanes == 16:
            lines.extend(
                [
                    f"        const float* gl = glv + {g_expr} * 16 * {n_leaves};",
                    "        __m512i offs = _mm512_add_epi32(idx, "
                    f"{self._leaf_offsets_expr(16, n_leaves)});",
                    "        __m512 lv = _mm512_i32gather_ps(offs, gl, 4);",
                    "        accv = _mm512_add_ps(accv, lv);",
                ]
            )
        else:
            lines.extend(
                [
                    f"        const float* gl = glv + {g_expr} * 8 * {n_leaves};",
                    "        __m256i offs = _mm256_add_epi32(idx, "
                    f"{self._leaf_offsets_expr(8, n_leaves)});",
                    "        __m256 lv = _mm256_i32gather_ps(gl, offs, 4);",
                    "        accv = _mm256_add_ps(accv, lv);",
                ]
            )

    def _append_vector_hsum(self, lines: list[str], lanes: int) -> None:
        """Emit the final horizontal reduction of the vector accumulator."""
        if lanes == 16:
            lines.append("    total += _mm512_reduce_add_ps(accv);")
        else:
            lines.extend(
                [
                    "    __m128 lo = _mm256_castps256_ps128(accv);",
                    "    __m128 hi = _mm256_extractf128_ps(accv, 1);",
                    "    __m128 sumv = _mm_add_ps(lo, hi);",
                    "    sumv = _mm_hadd_ps(sumv, sumv);",
                    "    sumv = _mm_hadd_ps(sumv, sumv);",
                    "    total += _mm_cvtss_f32(sumv);",
                ]
            )

    def _append_leaf_sum(self, lines: list[str], n_leaves: int, lanes: int) -> None:
        """Append scalar accumulation of ``lanes`` leaf lookups for one group."""
        terms = []
        for lane in range(lanes):
            expr = f"gl[{lane * n_leaves} + ii[{lane}]]"
            terms.append(f"(double){expr}" if self.accum_double else expr)
        width = 4
        chunks = [" + ".join(terms[i : i + width]) for i in range(0, len(terms), width)]
        for i, chunk in enumerate(chunks):
            prefix = "        total += " if i == 0 else "              + "
            suffix = ";" if i == len(chunks) - 1 else ""
            lines.append(prefix + chunk + suffix)

    def _generate_predict_function(self, data: ObliviousForestData) -> str:
        ft = self.float_type
        rt = self.predict_type
        sfx = self.suffix
        init_val = f"{self.base_score}{sfx}" if self.base_score != 0.0 else f"0.0{sfx}"
        if self.accum_double:
            init_val = f"static_cast<double>({init_val})"

        # LightGBM (<=): bit=1 when fv > th -> _CMP_GT_OS
        # XGBoost (<):  bit=1 when fv >= th -> _CMP_GE_OS
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp = ">=" if self.use_strict_lt else ">"

        n_trees = data.n_trees
        depth = data.depth
        n_leaves = data.n_leaves_per_tree
        lanes = self.lane_count
        n_groups = n_trees // lanes
        remainder = n_trees % lanes
        is_avx512 = self.simd_isa == "avx512"
        isa_label = "AVX-512F 16-lane" if is_avx512 else "AVX2 8-lane"
        flag_label = "-mavx512f" if is_avx512 else "-mavx2"
        vec_leaf = ft == "float" and not self.accum_double

        gfi, gth, glv = self._rearrange_for_simd(data)
        total_gfi = n_groups * lanes * depth
        total_gth = n_groups * lanes * depth
        total_glv = n_groups * lanes * n_leaves

        # Namespace-scope internal-linkage tables avoid function-local static
        # STB_GNU_UNIQUE symbols that the dynamic linker merges across DSOs.
        prelude: list[str] = []
        if n_groups > 0:
            gfi_str = ", ".join(str(v) for v in gfi)
            gth_str = ", ".join(
                _fmt_threshold(v, self.use_strict_lt, self.float_type) for v in gth
            )
            glv_str = ", ".join(self._ff(v) for v in glv)
            prelude.extend(
                [
                    f"static constexpr int NG = {n_groups};",
                    f"static const int32_t gfi[{total_gfi}] = {{{gfi_str}}};",
                    f"static const {ft} gth[{total_gth}] = {{{gth_str}}};",
                    f"static const {ft} glv[{total_glv}] = {{{glv_str}}};",
                    "",
                ]
            )

        remainder_prelude: list[str] = []
        if remainder > 0:
            start_tree = n_groups * lanes
            rfi: list[int] = []
            rth: list[float] = []
            rlv: list[float] = []
            for t in range(start_tree, n_trees):
                for d in range(depth):
                    rfi.append(data.feature_ids[t * depth + d])
                    rth.append(data.thresholds[t * depth + d])
                for li in range(n_leaves):
                    rlv.append(data.leaf_values[t * n_leaves + li])
            rfi_str = ", ".join(str(v) for v in rfi)
            rth_str = ", ".join(
                _fmt_threshold(v, self.use_strict_lt, self.float_type) for v in rth
            )
            rlv_str = ", ".join(self._ff(v) for v in rlv)
            remainder_prelude.extend(
                [
                    f"static constexpr int REM = {remainder};",
                    f"static const int32_t rfi[{remainder * depth}] = {{{rfi_str}}};",
                    f"static const {ft} rth[{remainder * depth}] = {{{rth_str}}};",
                    f"static const {ft} rlv[{remainder * n_leaves}] = {{{rlv_str}}};",
                    "",
                ]
            )

        lines: list[str] = [*prelude, *remainder_prelude]
        lines.extend(
            [
                "/**",
                f" * Single sample prediction (oblivious SIMD {isa_label}).",
                f" * Thread-safe. Requires {flag_label} compile flag.",
                " */",
                '__attribute__((optimize("O3")))',
                f"inline {rt} predict(const {ft}* features, size_t n_features) {{",
                "    (void)n_features;",
                f"    {rt} total = {init_val};",
                "",
            ]
        )

        if n_groups > 0:
            if vec_leaf:
                if is_avx512:
                    lines.append("    __m512 accv = _mm512_setzero_ps();")
                else:
                    lines.append("    __m256 accv = _mm256_setzero_ps();")
                lines.append("")

            if self.feature_mode == "gather":
                if is_avx512:
                    lines.extend(
                        [
                            "    // SIMD loop: 16 trees per group",
                            "    for (int g = 0; g < NG; g++) {",
                            "        __m512i idx = _mm512_setzero_si512();",
                            "        const int32_t* gf = gfi + g * 16 * DEPTH;",
                            f"        const {ft}* gt = gth + g * 16 * DEPTH;",
                            "",
                            "        for (int d = 0; d < DEPTH; d++) {",
                            "            __m512i fids = _mm512_loadu_si512((const void*)(gf + d * 16));",
                            "            __m512 fvals = _mm512_i32gather_ps(fids, features, 4);",
                            "            __m512 ths = _mm512_loadu_ps(gt + d * 16);",
                            f"            __mmask16 cmp = _mm512_cmp_ps_mask(fvals, ths, {simd_pred});",
                            "            idx = _mm512_mask_add_epi32("
                            "idx, cmp, idx, _mm512_set1_epi32(1 << d));",
                            "        }",
                            "",
                        ]
                    )
                    if vec_leaf:
                        self._append_vector_leaf_accum(lines, "g", n_leaves, 16)
                    else:
                        lines.extend(
                            [
                                "        alignas(64) int ii[16];",
                                "        _mm512_store_si512((void*)ii, idx);",
                                f"        const {ft}* gl = glv + g * 16 * {n_leaves};",
                            ]
                        )
                else:
                    lines.extend(
                        [
                            "    // SIMD loop: 8 trees per group",
                            "    for (int g = 0; g < NG; g++) {",
                            "        __m256i idx = _mm256_set1_epi32(0);",
                            "        const int32_t* gf = gfi + g * 8 * DEPTH;",
                            f"        const {ft}* gt = gth + g * 8 * DEPTH;",
                            "",
                            "        for (int d = 0; d < DEPTH; d++) {",
                            "            __m256i fids = _mm256_loadu_si256((const __m256i*)(gf + d * 8));",
                            "            __m256 fvals = _mm256_i32gather_ps(features, fids, 4);",
                            "            __m256 ths = _mm256_loadu_ps(gt + d * 8);",
                            f"            __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});",
                            "            __m256i bit = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1 << d));",
                            "            idx = _mm256_or_si256(idx, bit);",
                            "        }",
                            "",
                        ]
                    )
                    if vec_leaf:
                        self._append_vector_leaf_accum(lines, "g", n_leaves, 8)
                    else:
                        lines.extend(
                            [
                                "        alignas(32) int ii[8];",
                                "        _mm256_store_si256((__m256i*)ii, idx);",
                                f"        const {ft}* gl = glv + g * 8 * {n_leaves};",
                            ]
                        )
                if not vec_leaf:
                    self._append_leaf_sum(lines, n_leaves, lanes)
                lines.append("    }")
                lines.append("")
            else:
                max_feat = max(data.feature_ids, default=0) + 1
                if is_avx512:
                    lines.extend(
                        [
                            f"    alignas(64) float bcast[{max_feat} * 16];",
                            f"    for (int f = 0; f < {max_feat}; ++f) "
                            "_mm512_store_ps(bcast + f * 16, _mm512_set1_ps(features[f]));",
                            "    // Pre-broadcast feature supply + compile-time blend masks",
                        ]
                    )
                    for g in range(n_groups):
                        lines.append("    {")
                        lines.append("        __m512i idx = _mm512_setzero_si512();")
                        for d in range(depth):
                            fids16 = [
                                data.feature_ids[(g * 16 + lane) * depth + d]
                                for lane in range(16)
                            ]
                            distinct16: list[int] = []
                            for fid16 in fids16:
                                if fid16 not in distinct16:
                                    distinct16.append(fid16)
                            lines.append("        {")
                            lines.append(
                                "            __m512 fvals = "
                                f"_mm512_load_ps(bcast + {distinct16[0]} * 16);"
                            )
                            for fid16 in distinct16[1:]:
                                mask16 = 0
                                for lane, f in enumerate(fids16):
                                    if f == fid16:
                                        mask16 |= 1 << lane
                                lines.append(
                                    "            fvals = _mm512_mask_blend_ps("
                                    f"static_cast<__mmask16>(0x{mask16:04x}u), "
                                    "fvals, "
                                    f"_mm512_load_ps(bcast + {fid16} * 16));"
                                )
                            pos = (g * depth + d) * 16
                            lines.append(
                                f"            __m512 ths = _mm512_loadu_ps(gth + {pos});"
                            )
                            lines.append(
                                "            __mmask16 cmp = "
                                f"_mm512_cmp_ps_mask(fvals, ths, {simd_pred});"
                            )
                            lines.append(
                                "            idx = _mm512_mask_add_epi32("
                                "idx, cmp, idx, _mm512_set1_epi32("
                                f"{1 << d}));"
                            )
                            lines.append("        }")
                        if vec_leaf:
                            self._append_vector_leaf_accum(lines, str(g), n_leaves, 16)
                        else:
                            lines.append("        alignas(64) int ii[16];")
                            lines.append("        _mm512_store_si512((void*)ii, idx);")
                            lines.append(
                                f"        const {ft}* gl = glv + {g} * 16 * {n_leaves};"
                            )
                            self._append_leaf_sum(lines, n_leaves, lanes)
                        lines.append("    }")
                    lines.append("")
                else:
                    lines.extend(
                        [
                            f"    alignas(32) float bcast[{max_feat} * 8];",
                            f"    for (int f = 0; f < {max_feat}; ++f) "
                            "_mm256_store_ps(bcast + f * 8, _mm256_set1_ps(features[f]));",
                            "    // Pre-broadcast feature supply + compile-time blend masks",
                        ]
                    )
                    for g in range(n_groups):
                        lines.append("    {")
                        lines.append("        __m256i idx = _mm256_set1_epi32(0);")
                        for d in range(depth):
                            fids = [
                                data.feature_ids[(g * 8 + lane) * depth + d]
                                for lane in range(8)
                            ]
                            distinct: list[int] = []
                            for fid in fids:
                                if fid not in distinct:
                                    distinct.append(fid)
                            lines.append("        {")
                            lines.append(
                                "            __m256 fvals = "
                                f"_mm256_load_ps(bcast + {distinct[0]} * 8);"
                            )
                            for fid in distinct[1:]:
                                mask_vals = [-1 if f == fid else 0 for f in fids]
                                ms = ", ".join(map(str, mask_vals))
                                lines.append(
                                    "            { __m256 m = _mm256_castsi256_ps("
                                    f"_mm256_setr_epi32({ms}));"
                                )
                                lines.append(
                                    "              fvals = _mm256_blendv_ps(fvals, "
                                    f"_mm256_load_ps(bcast + {fid} * 8), m); }}"
                                )
                            pos = (g * depth + d) * 8
                            lines.append(
                                f"            __m256 ths = _mm256_loadu_ps(gth + {pos});"
                            )
                            lines.append(
                                "            __m256 cmp = "
                                f"_mm256_cmp_ps(fvals, ths, {simd_pred});"
                            )
                            lines.append(
                                "            __m256i bit = _mm256_and_si256("
                                "_mm256_castps_si256(cmp), "
                                f"_mm256_set1_epi32({1 << d}));"
                            )
                            lines.append("            idx = _mm256_or_si256(idx, bit);")
                            lines.append("        }")
                        if vec_leaf:
                            self._append_vector_leaf_accum(lines, str(g), n_leaves, 8)
                        else:
                            lines.append("        alignas(32) int ii[8];")
                            lines.append(
                                "        _mm256_store_si256((__m256i*)ii, idx);"
                            )
                            lines.append(
                                f"        const {ft}* gl = glv + {g} * 8 * {n_leaves};"
                            )
                            self._append_leaf_sum(lines, n_leaves, lanes)
                        lines.append("    }")
                    lines.append("")

            if vec_leaf:
                self._append_vector_hsum(lines, lanes)
                lines.append("")

        # --- Remainder trees (scalar fallback) ---
        if remainder > 0:
            lines.extend(
                [
                    "    for (int t = 0; t < REM; t++) {",
                    "        int idx = 0;",
                    "        for (int d = 0; d < DEPTH; d++)",
                    f"            idx |= (features[rfi[t * DEPTH + d]] {scalar_cmp} rth[t * DEPTH + d]) << d;",
                    f"        total += static_cast<{rt}>(rlv[t * N_LEAVES + idx]);"
                    if self.accum_double
                    else "        total += rlv[t * N_LEAVES + idx];",
                    "    }",
                ]
            )

        lines.extend(
            [
                "    return total;",
                "}",
            ]
        )

        return "\n".join(lines)

    def _rearrange_for_simd(
        self,
        data: ObliviousForestData,
    ) -> tuple[list[int], list[float], list[float]]:
        """将 per-tree 展平数据重排为 SIMD 组格式.

        Per-tree layout: fi[t*DEPTH + d], th[t*DEPTH + d], lv[t*N_LEAVES + l]
        SIMD layout: gfi[g*L*DEPTH + d*L + lane], gth[同], glv[g*L*N_LEAVES + lane*N_LEAVES + l]
        where L is ``self.lane_count`` (8 for AVX2, 16 for AVX-512).

        Returns:
            (gfi, gth, glv) 重排后的数组
        """
        lanes = self.lane_count
        n_groups = data.n_trees // lanes
        depth = data.depth
        n_leaves = data.n_leaves_per_tree

        gfi: list[int] = []
        gth: list[float] = []
        glv: list[float] = []

        for g in range(n_groups):
            for d in range(depth):
                for lane in range(lanes):
                    t = g * lanes + lane
                    gfi.append(data.feature_ids[t * depth + d])
                    gth.append(data.thresholds[t * depth + d])
            for lane in range(lanes):
                t = g * lanes + lane
                for li in range(n_leaves):
                    glv.append(data.leaf_values[t * n_leaves + li])

        return gfi, gth, glv


__all__ = ["ObliviousSimdGenerator"]
