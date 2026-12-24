"""Oblivious SIMD (AVX2) C++ code generator."""

from __future__ import annotations

from ..core.tree import _fmt_threshold
from .oblivious_generator import ObliviousForestData, ObliviousGenerator


class ObliviousSimdGenerator(ObliviousGenerator):
    """生成 AVX2 SIMD 版 C++ 代码.

    算法:
        将 8 棵树编为一组, 使用 AVX2 gather 并行遍历:
        for each group of 8 trees:
            idx = 0
            for d in 0..DEPTH-1:
                fids = load 8 feature IDs
                fvals = gather_ps(features, fids)
                ths = load 8 thresholds
                cmp = fvals > ths
                idx |= (cmp & (1<<d))
            extract 8 indices, lookup 8 leaf values, sum

    特点:
        - L1i 命中率 98.5% (0.5KB 循环代码)
        - 8 路并行, 摊销 gather 开销
        - 总流量仅 if_else 的 10%
        - 需要 AVX2 支持 (-mavx2)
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
    ) -> None:
        if feature_mode not in ("gather", "blend"):
            raise ValueError(
                f"Invalid feature_mode: '{feature_mode}'. Expected 'gather' or 'blend'"
            )
        self.feature_mode = feature_mode
        super().__init__(
            namespace=namespace,
            float_type=float_type,
            max_k=max_k,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            accum_double=accum_double,
        )

    def _get_extra_includes(self) -> list[str]:
        return ["#include <vector>", "#include <immintrin.h>"]

    def _generate_data_arrays(self, data: ObliviousForestData) -> list[str]:
        """SIMD 版不使用基类的 fi/th/lv, 由 predict 函数内部生成 gfi/gth/glv."""
        return []

    def _generate_predict_function(self, data: ObliviousForestData) -> str:
        ft = self.float_type
        rt = self.predict_type
        sfx = self.suffix
        init_val = f"{self.base_score}{sfx}" if self.base_score != 0.0 else f"0.0{sfx}"
        if self.accum_double:
            init_val = f"static_cast<double>({init_val})"

        # LightGBM (<=): bit=1 when fv > th → _CMP_GT_OS
        # XGBoost (<):  bit=1 when fv >= th → _CMP_GE_OS
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp = ">=" if self.use_strict_lt else ">"

        n_trees = data.n_trees
        depth = data.depth
        n_leaves = data.n_leaves_per_tree
        n_groups = n_trees // 8
        remainder = n_trees % 8

        lines: list[str] = []

        lines.extend(
            [
                "/**",
                " * Single sample prediction (oblivious SIMD AVX2).",
                " * Thread-safe. Requires -mavx2 compile flag.",
                " */",
                '__attribute__((optimize("O3")))',
                f"inline {rt} predict(const {ft}* features, size_t n_features) {{",
                "    (void)n_features;",
                f"    {rt} total = {init_val};",
                "",
            ]
        )

        # --- SIMD 组数据 (展平: gfi, gth, glv) ---
        gfi, gth, glv = self._rearrange_for_simd(data)

        total_gfi = n_groups * 8 * depth
        total_gth = n_groups * 8 * depth
        total_glv = n_groups * 8 * n_leaves

        if n_groups > 0:
            gfi_str = ", ".join(str(v) for v in gfi)
            gth_str = ", ".join(
                _fmt_threshold(v, self.use_strict_lt, self.float_type) for v in gth
            )
            glv_str = ", ".join(self._ff(v) for v in glv)

            lines.extend(
                [
                    f"    static constexpr int NG = {n_groups};",
                    "",
                    f"    static const int32_t gfi[{total_gfi}] = {{{gfi_str}}};",
                    f"    static const {ft} gth[{total_gth}] = {{{gth_str}}};",
                    f"    static const {ft} glv[{total_glv}] = {{{glv_str}}};",
                    "",
                ]
            )

            def _append_leaf_sum(group_expr: str) -> None:
                """Emit accumulation of 8 leaf lookups for one 8-tree group."""
                lines.append(
                    (
                        f"        total += (double)gl[ii[0]] + (double)gl[{n_leaves} + ii[1]] + (double)gl[{2 * n_leaves} + ii[2]] + (double)gl[{3 * n_leaves} + ii[3]]"
                        if self.accum_double
                        else f"        total += gl[ii[0]] + gl[{n_leaves} + ii[1]] + gl[{2 * n_leaves} + ii[2]] + gl[{3 * n_leaves} + ii[3]]"
                    )
                )
                lines.append(
                    (
                        f"              + (double)gl[{4 * n_leaves} + ii[4]] + (double)gl[{5 * n_leaves} + ii[5]] + (double)gl[{6 * n_leaves} + ii[6]] + (double)gl[{7 * n_leaves} + ii[7]];"
                        if self.accum_double
                        else f"              + gl[{4 * n_leaves} + ii[4]] + gl[{5 * n_leaves} + ii[5]] + gl[{6 * n_leaves} + ii[6]] + gl[{7 * n_leaves} + ii[7]];"
                    )
                )

            if self.feature_mode == "gather":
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
                        "        alignas(32) int ii[8];",
                        "        _mm256_store_si256((__m256i*)ii, idx);",
                        f"        const {ft}* gl = glv + g * 8 * {n_leaves};",
                    ]
                )
                _append_leaf_sum("g")
                lines.append("    }")
                lines.append("")
            else:
                max_feat = max(data.feature_ids, default=0) + 1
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
                            mask = [-1 if f == fid else 0 for f in fids]
                            ms = ", ".join(map(str, mask))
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
                    lines.append("        alignas(32) int ii[8];")
                    lines.append("        _mm256_store_si256((__m256i*)ii, idx);")
                    lines.append(
                        f"        const {ft}* gl = glv + {g} * 8 * {n_leaves};"
                    )
                    _append_leaf_sum(str(g))
                    lines.append("    }")
                lines.append("")

        # --- Remainder trees (scalar fallback) ---
        if remainder > 0:
            start_tree = n_groups * 8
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

            lines.extend(
                [
                    f"    static constexpr int REM = {remainder};",
                    "",
                    f"    // Remainder ({remainder} trees, scalar fallback)",
                    f"    static const int32_t rfi[{remainder * depth}] = {{{rfi_str}}};",
                    f"    static const {ft} rth[{remainder * depth}] = {{{rth_str}}};",
                    f"    static const {ft} rlv[{remainder * n_leaves}] = {{{rlv_str}}};",
                    "",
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

    @staticmethod
    def _rearrange_for_simd(
        data: ObliviousForestData,
    ) -> tuple[list[int], list[float], list[float]]:
        """将 per-tree 展平数据重排为 SIMD 组格式.

        Per-tree layout: fi[t*DEPTH + d], th[t*DEPTH + d], lv[t*N_LEAVES + l]
        SIMD layout: gfi[g*8*DEPTH + d*8 + lane], gth[同], glv[g*8*N_LEAVES + lane*N_LEAVES + l]

        Returns:
            (gfi, gth, glv) 重排后的数组
        """
        n_groups = data.n_trees // 8
        depth = data.depth
        n_leaves = data.n_leaves_per_tree

        gfi: list[int] = []
        gth: list[float] = []
        glv: list[float] = []

        for g in range(n_groups):
            for d in range(depth):
                for lane in range(8):
                    t = g * 8 + lane
                    gfi.append(data.feature_ids[t * depth + d])
                    gth.append(data.thresholds[t * depth + d])
            for lane in range(8):
                t = g * 8 + lane
                for li in range(n_leaves):
                    glv.append(data.leaf_values[t * n_leaves + li])

        return gfi, gth, glv
