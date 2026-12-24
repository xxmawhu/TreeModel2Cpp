"""Micro-optimized SoA NoPad generator with interleaved loads and prefetching.

Optimizations:
1. Interleave fi and th loads to overlap load latency
2. Prefetch next depth's data while computing current depth
3. Use restrict pointers for better aliasing info
4. SIMD leaf sum with horizontal add
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from treemodel2cpp.core.ds_tree import tree_to_ds
from treemodel2cpp.core.generator import Generator
from treemodel2cpp.core.tree import TreeData

if TYPE_CHECKING:
    pass


def _ff(v: float) -> str:
    if v == 0.0:
        return "0.0f"
    s = f"{v:.8g}"
    if (
        "." not in s
        and "e" not in s
        and "E" not in s
        and "inf" not in s
        and "nan" not in s
    ):
        s += ".0"
    return f"{s}f"


class SoaNoPadOptGenerator(Generator):
    """Micro-optimized SoA NoPad with interleaved loads and prefetching."""

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
    ):
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        ds_trees = [tree_to_ds(t) for t in trees]
        n_trees = len(ds_trees)
        max_depth = max(ds.max_depth for ds in ds_trees) if ds_trees else 0
        n_leaves = 1 << max_depth

        max_feat_id = max((fi for ds in ds_trees for fi in ds.feat_ids), default=0)
        if max_feat_id <= 255:
            fi_type = "uint8_t"
        elif max_feat_id <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        lines = self._generate_header(ds_trees, n_trees, max_depth, n_leaves, fi_type)
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self, ds_trees, n_trees, max_depth, n_leaves, fi_type
    ) -> list[str]:
        ft = self.float_type
        sfx = "f" if ft == "float" else ""
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp_op = ">=" if self.use_strict_lt else "<="

        lines = [
            "#pragma once",
            "#include <array>",
            "#include <cstdint>",
            "#include <immintrin.h>",
            "#include <vector>",
            "",
            f"namespace {self.namespace} {{",
            "",
            f"constexpr int N_TREES = {n_trees};",
            f"constexpr int MAX_DEPTH = {max_depth};",
            f"constexpr int N_LEAVES = {n_leaves};",
            "",
        ]

        # Same data arrays as soa_nopad
        for d in range(max_depth):
            npt = 1 << d
            total = n_trees * npt
            fi_d, th_d = [], []
            for ds in ds_trees:
                base_node = (1 << d) - 1
                for node_offset in range(npt):
                    idx = base_node + node_offset
                    if idx < len(ds.feat_ids):
                        fi_d.append(ds.feat_ids[idx])
                        th_d.append(ds.thresholds[idx])
                    else:
                        fi_d.append(0)
                        th_d.append(0.0)

            lines.append(f"alignas(64) static const {fi_type} fi_d{d}[{total}] = {{")
            for i in range(0, len(fi_d), 20):
                lines.append(f"    {', '.join(str(v) for v in fi_d[i : i + 20])},")
            lines.append("};\n")
            lines.append(f"alignas(64) static const {ft} th_d{d}[{total}] = {{")
            for i in range(0, len(th_d), 10):
                lines.append(f"    {', '.join(_ff(v) for v in th_d[i : i + 10])},")
            lines.append("};\n")

        # Leaf values
        lv_flat = []
        for ds in ds_trees:
            if ds.max_depth < max_depth:
                fanout = 1 << (max_depth - ds.max_depth)
                for lv_val in ds.leaf_values:
                    lv_flat.extend([lv_val] * fanout)
            else:
                lv_flat.extend(ds.leaf_values)
        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            lines.append(f"    {', '.join(_ff(v) for v in lv_flat[i : i + 10])},")
        lines.append("};\n")

        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"

        lines.append("/**")
        lines.append(
            " * Micro-optimized SoA NoPad with interleaved loads and prefetching."
        )
        lines.append(" */")
        lines.append(
            f"inline {ft} predict(const {ft}* __restrict fv, size_t n_features) {{"
        )
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # Depth 0 with interleaved loads
        lines.append("    // Depth 0: interleaved fi+th loads")
        lines.append("    {")
        lines.append("        int t = 0;")
        lines.append("        for (; t + 7 < N_TREES; t += 8) {")
        lines.append("            int fi0 = fi_d0[t+0], fi1 = fi_d0[t+1];")
        lines.append("            int fi2 = fi_d0[t+2], fi3 = fi_d0[t+3];")
        lines.append("            int fi4 = fi_d0[t+4], fi5 = fi_d0[t+5];")
        lines.append("            int fi6 = fi_d0[t+6], fi7 = fi_d0[t+7];")
        lines.append("            ")
        lines.append("            float fv0 = fv[fi0], fv1 = fv[fi1];")
        lines.append("            float fv2 = fv[fi2], fv3 = fv[fi3];")
        lines.append("            float fv4 = fv[fi4], fv5 = fv[fi5];")
        lines.append("            float fv6 = fv[fi6], fv7 = fv[fi7];")
        lines.append("            ")
        lines.append("            __m256 ths = _mm256_load_ps(&th_d0[t]);")
        lines.append(
            "            __m256 fvals = _mm256_set_ps(fv7, fv6, fv5, fv4, fv3, fv2, fv1, fv0);"
        )
        lines.append(
            f"            __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
        )
        lines.append(
            "            __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
        )
        lines.append(
            "            _mm256_store_si256((__m256i*)(nodes+t), _mm256_add_epi32(_mm256_set1_epi32(1), gr));"
        )
        lines.append("        }")
        lines.append("        for (; t < N_TREES; t++)")
        lines.append(
            f"            nodes[t] = (fv[fi_d0[t]] {scalar_cmp_op} th_d0[t]) ? 1 : 2;"
        )
        lines.append("    }")
        lines.append("")

        # Depth 1+ with interleaved loads and prefetching
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(f"    // Depth {d}: interleaved loads + prefetch")
            if d + 1 < max_depth:
                next_node_base = (1 << (d + 1)) - 1
                next_npt = 1 << (d + 1)

            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")
            # Compute offsets
            for i in range(8):
                lines.append(
                    f"            int off{i} = (t+{i})*{npt} + (nodes[t+{i}] - {node_base});"
                )

            lines.append("")
            # Load all 8 fi first, then interleave fv and th loads
            lines.append(f"            int fi0 = fi_d{d}[off0], fi1 = fi_d{d}[off1];")
            lines.append(f"            int fi2 = fi_d{d}[off2], fi3 = fi_d{d}[off3];")
            lines.append(f"            int fi4 = fi_d{d}[off4], fi5 = fi_d{d}[off5];")
            lines.append(f"            int fi6 = fi_d{d}[off6], fi7 = fi_d{d}[off7];")
            lines.append("")

            # Interleave fv and th loads (fv depends on fi, th doesn't)
            lines.append(
                "            float fv0 = fv[fi0]; float th0 = th_d" + str(d) + "[off0];"
            )
            lines.append(
                "            float fv1 = fv[fi1]; float th1 = th_d" + str(d) + "[off1];"
            )
            lines.append(
                "            float fv2 = fv[fi2]; float th2 = th_d" + str(d) + "[off2];"
            )
            lines.append(
                "            float fv3 = fv[fi3]; float th3 = th_d" + str(d) + "[off3];"
            )
            lines.append(
                "            float fv4 = fv[fi4]; float th4 = th_d" + str(d) + "[off4];"
            )
            lines.append(
                "            float fv5 = fv[fi5]; float th5 = th_d" + str(d) + "[off5];"
            )
            lines.append(
                "            float fv6 = fv[fi6]; float th6 = th_d" + str(d) + "[off6];"
            )
            lines.append(
                "            float fv7 = fv[fi7]; float th7 = th_d" + str(d) + "[off7];"
            )
            lines.append("")

            # Prefetch next depth's data for both children
            if d + 1 < max_depth:
                lines.append(
                    "            // Prefetch next depth's fi for both possible children"
                )
                for i in range(8):
                    lines.append(f"            {{ int nd{i} = nodes[t+{i}];")
                    lines.append(
                        f"              int loff{i} = (t+{i})*{next_npt} + (2*nd{i}+1 - {next_node_base});"
                    )
                    lines.append(
                        f"              int roff{i} = (t+{i})*{next_npt} + (2*nd{i}+2 - {next_node_base});"
                    )
                    lines.append(
                        f"              _mm_prefetch((const char*)&fi_d{d + 1}[loff{i}], _MM_HINT_T0);"
                    )
                    lines.append(
                        f"              _mm_prefetch((const char*)&fi_d{d + 1}[roff{i}], _MM_HINT_T0);"
                    )
                    lines.append(
                        f"              _mm_prefetch((const char*)&th_d{d + 1}[loff{i}], _MM_HINT_T0);"
                    )
                    lines.append(
                        f"              _mm_prefetch((const char*)&th_d{d + 1}[roff{i}], _MM_HINT_T0); }}"
                    )
                lines.append("")

            lines.append(
                "            __m256 fvals = _mm256_set_ps(fv7, fv6, fv5, fv4, fv3, fv2, fv1, fv0);"
            )
            lines.append(
                "            __m256 ths   = _mm256_set_ps(th7, th6, th5, th4, th3, th2, th1, th0);"
            )
            lines.append("")
            lines.append(
                f"            __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
            )
            lines.append(
                "            __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
            )
            lines.append(
                "            __m256i nd = _mm256_load_si256((__m256i*)(nodes+t));"
            )
            lines.append(
                "            nd = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd, 1), _mm256_set1_epi32(1)), gr);"
            )
            lines.append("            _mm256_store_si256((__m256i*)(nodes+t), nd);")
            lines.append("        }")
            lines.append("        for (; t < N_TREES; t++) {")
            lines.append(f"            int off = t*{npt} + (nodes[t] - {node_base});")
            lines.append("            int gr;")
            lines.append(
                f"            gr = (fv[fi_d{d}[off]] {scalar_cmp_op} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # SIMD leaf sum with horizontal add
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    int t = 0;")
        lines.append("    __m256 sum8 = _mm256_setzero_ps();")
        lines.append("    for (; t + 7 < N_TREES; t += 8) {")
        lines.append("        __m256i nd8 = _mm256_load_si256((__m256i*)(nodes+t));")
        lines.append(
            "        nd8 = _mm256_sub_epi32(nd8, _mm256_set1_epi32(N_LEAVES - 1));"
        )
        # Need to compute: lv[t*N_LEAVES + nd[t]], ..., lv[t*N_LEAVES + nd[t+7]]
        # Since t changes per group, we can't use _mm256_i32gather with a single base
        # Use scalar gathers into SIMD
        lines.append("        __m256 lv8 = _mm256_set_ps(")
        lines.append("            lv[(t+7)*N_LEAVES + nodes[t+7] - (N_LEAVES - 1)],")
        lines.append("            lv[(t+6)*N_LEAVES + nodes[t+6] - (N_LEAVES - 1)],")
        lines.append("            lv[(t+5)*N_LEAVES + nodes[t+5] - (N_LEAVES - 1)],")
        lines.append("            lv[(t+4)*N_LEAVES + nodes[t+4] - (N_LEAVES - 1)],")
        lines.append("            lv[(t+3)*N_LEAVES + nodes[t+3] - (N_LEAVES - 1)],")
        lines.append("            lv[(t+2)*N_LEAVES + nodes[t+2] - (N_LEAVES - 1)],")
        lines.append("            lv[(t+1)*N_LEAVES + nodes[t+1] - (N_LEAVES - 1)],")
        lines.append("            lv[(t+0)*N_LEAVES + nodes[t+0] - (N_LEAVES - 1)]);")
        lines.append("        sum8 = _mm256_add_ps(sum8, lv8);")
        lines.append("    }")
        lines.append("    // Horizontal sum")
        lines.append("    __m128 hi = _mm256_extractf128_ps(sum8, 1);")
        lines.append("    __m128 lo = _mm256_castps256_ps128(sum8);")
        lines.append("    __m128 sum4 = _mm_add_ps(hi, lo);")
        lines.append("    sum4 = _mm_hadd_ps(sum4, sum4);")
        lines.append("    sum4 = _mm_hadd_ps(sum4, sum4);")
        lines.append("    sum += _mm_cvtss_f32(sum4);")
        lines.append("    for (; t < N_TREES; t++)")
        lines.append("        sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];")
        lines.append("    return sum;")
        lines.append("}")
        lines.append("")

        # Overloads
        lines.append(f"inline {ft} predict(const std::vector<{ft}>& fv) {{")
        lines.append("    return predict(fv.data(), fv.size());")
        lines.append("}")
        lines.append("")
        lines.append("template <size_t N>")
        lines.append(f"inline {ft} predict(const std::array<{ft}, N>& fv) {{")
        lines.append("    return predict(fv.data(), N);")
        lines.append("}")
        lines.append("")
        lines.append(f"}}  // namespace {self.namespace}")
        return lines
