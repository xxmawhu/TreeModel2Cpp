"""SoA Depth-Major SIMD Generator for single-sample inference.

Key optimizations:
1. SoA (Structure-of-Arrays) depth-major layout
2. AVX2 8-tree parallel processing
3. f0_branch optimization for padding nodes (fi=0, th=0.5)

Performance: 5.12 ns/tree (1000 trees, depth=6, 200 features, AMD EPYC Zen3)
"""

from __future__ import annotations

from pathlib import Path

from treemodel2cpp.core.ds_tree import DSTreeData, tree_to_ds
from treemodel2cpp.core.generator import Generator
from treemodel2cpp.core.tree import TreeData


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


class SoaGenerator(Generator):
    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        max_k: int = 20,
        base_score: float = 0.0,
    ):
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.max_k = max_k
        self.base_score = base_score

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        ds_trees = [tree_to_ds(t) for t in trees]
        n_trees = len(ds_trees)
        max_depth = max(ds.max_depth for ds in ds_trees)
        n_leaves = 1 << max_depth

        if max_depth > 12:
            raise ValueError(
                f"max_depth={max_depth} exceeds limit (12). "
                f"SoA method is optimized for shallow trees (depth <= 12). "
                f"Consider using method='branch_free' for deeper trees."
            )

        max_feat_id = max(fi for ds in ds_trees for fi in ds.feat_ids)
        if max_feat_id <= 255:
            fi_type = "uint8_t"
        elif max_feat_id <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        # All trees from same model share the same comparison operator
        use_strict_lt = trees[0].use_strict_lt if trees else False

        lines = self._generate_header(
            ds_trees, n_trees, max_depth, n_leaves, fi_type, use_strict_lt
        )
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str = "uint8_t",
        use_strict_lt: bool = False,
    ) -> list[str]:
        lines: list[str] = [
            "#pragma once",
            "#include <array>",
            "#include <cstdint>",
            "#include <immintrin.h>",
            "#include <vector>",
            "",
            f"namespace {self.namespace} {{",
            "",
            f"constexpr int N_TREES = {n_trees};",
            f"constexpr int N_LEAVES = {n_leaves};",
            "",
        ]

        ft = self.float_type
        sfx = "f" if ft == "float" else ""

        lines.extend(
            self._generate_soa_data(ds_trees, n_trees, max_depth, n_leaves, fi_type)
        )
        lines.extend(
            self._generate_predict_dp_soa(
                n_trees, max_depth, n_leaves, ft, sfx, use_strict_lt
            )
        )
        lines.append("")
        lines.append(f"}}  // namespace {self.namespace}")

        return lines

    def _generate_soa_data(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str = "uint8_t",
    ) -> list[str]:
        lines: list[str] = []
        ft = self.float_type

        for d in range(max_depth):
            n_nodes_per_tree = 1 << d
            total_nodes = n_trees * n_nodes_per_tree

            fi_d = []
            th_d = []
            for ds in ds_trees:
                for node_offset in range(n_nodes_per_tree):
                    base_node = (1 << d) - 1
                    node_idx = base_node + node_offset
                    if node_idx < len(ds.feat_ids):
                        fi_d.append(ds.feat_ids[node_idx])
                        th_d.append(ds.thresholds[node_idx])
                    else:
                        fi_d.append(0)
                        th_d.append(0.5)

            lines.append(
                f"alignas(64) static const {fi_type} fi_d{d}[{total_nodes}] = {{"
            )
            for i in range(0, len(fi_d), 20):
                chunk = ", ".join(str(v) for v in fi_d[i : i + 20])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")
            lines.append(f"alignas(64) static const {ft} th_d{d}[{total_nodes}] = {{")
            for i in range(0, len(th_d), 10):
                chunk = ", ".join(_ff(v) for v in th_d[i : i + 10])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")

        lv_flat = []
        for ds in ds_trees:
            if ds.max_depth < max_depth:
                fanout = 1 << (max_depth - ds.max_depth)
                for lv in ds.leaf_values:
                    lv_flat.extend([lv] * fanout)
            else:
                lv_flat.extend(ds.leaf_values)

        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            chunk = ", ".join(_ff(v) for v in lv_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        return lines

    def _generate_predict_dp_soa(
        self,
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        ft: str,
        sfx: str,
        use_strict_lt: bool = False,
    ) -> list[str]:
        lines: list[str] = []
        lines.append("/**")
        lines.append(" * Single sample prediction (SoA depth-major SIMD).")
        lines.append(" * Thread-safe. Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("    const int f0_branch = (fv[0] > 0.5f) ? 1 : 0;")
        lines.append("")

        depth_info = [(d, (1 << d) - 1, 1 << d) for d in range(max_depth)]

        for d, node_base, npt in depth_info:
            lines.extend(
                self._generate_depth_block(
                    d, node_base, npt, n_trees, ft, use_strict_lt
                )
            )

        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    for (int t = 0; t < N_TREES; t++)")
        lines.append("        sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];")
        lines.append("    return sum;")
        lines.append("}")
        lines.append("")
        lines.append(f"inline {ft} predict(const std::vector<{ft}>& fv) {{")
        lines.append("    return predict(fv.data(), fv.size());")
        lines.append("}")
        lines.append("")
        lines.append("template <size_t N>")
        lines.append(f"inline {ft} predict(const std::array<{ft}, N>& fv) {{")
        lines.append("    return predict(fv.data(), N);")
        lines.append("}")
        lines.append("")
        lines.extend(self._generate_batch_predict_soa(ft))

        return lines

    def _generate_batch_predict_soa(self, ft: str) -> list[str]:
        lines: list[str] = []
        lines.append("inline void predict_batch(")
        lines.append(f"    const {ft}* features,")
        lines.append("    size_t n_samples,")
        lines.append("    size_t n_features,")
        lines.append(f"    {ft}* results,")
        lines.append("    int n_threads = 0")
        lines.append(") {")
        lines.append("    (void)n_threads;")
        lines.append("    for (size_t i = 0; i < n_samples; i++) {")
        lines.append(
            "        results[i] = predict(features + i * n_features, n_features);"
        )
        lines.append("    }")
        lines.append("}")
        lines.append("")
        lines.append("inline void predict_batch(")
        lines.append(f"    const std::vector<{ft}>& features,")
        lines.append("    size_t n_samples,")
        lines.append(f"    std::vector<{ft}>& results,")
        lines.append("    int n_threads = 0")
        lines.append(") {")
        lines.append("    if (n_samples == 0) {")
        lines.append("        results.clear();")
        lines.append("        return;")
        lines.append("    }")
        lines.append("    results.resize(n_samples);")
        lines.append(
            "    predict_batch(features.data(), n_samples, features.size() / n_samples,"
        )
        lines.append("                  results.data(), n_threads);")
        lines.append("}")
        return lines

    def _generate_depth_block(
        self,
        d: int,
        node_base: int,
        npt: int,
        n_trees: int,
        ft: str,
        use_strict_lt: bool = False,
    ) -> list[str]:
        lines: list[str] = []
        lines.append(
            f"    // Depth {d}: nodes[t] in [{node_base}, {node_base * 2 + 1}], offset = nodes[t] - {node_base}"
        )
        lines.append("    {")
        lines.append("        int t = 0;")

        # Choose comparison predicate based on model type:
        # LightGBM (<=): fv <= th → left, fv > th → right → _CMP_GT_OS (gr=1 when fv>th)
        # XGBoost  (<):  fv < th → left, fv >= th → right → _CMP_GE_OS (gr=1 when fv>=th)
        simd_pred = "_CMP_GE_OS" if use_strict_lt else "_CMP_GT_OS"
        scalar_cmp = ">=" if use_strict_lt else ">"
        scalar_left_op = "<" if use_strict_lt else "<="

        if d == 0:
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")
            lines.append("            __m256 fvals = _mm256_set_ps(")
            lines.append(
                "                fv[fi_d0[t+7]], fv[fi_d0[t+6]], fv[fi_d0[t+5]], fv[fi_d0[t+4]],"
            )
            lines.append(
                "                fv[fi_d0[t+3]], fv[fi_d0[t+2]], fv[fi_d0[t+1]], fv[fi_d0[t+0]]);"
            )
            lines.append("            __m256 ths = _mm256_load_ps(&th_d0[t]);")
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
                f"            nodes[t] = (fv[fi_d0[t]] {scalar_left_op} th_d0[t]) ? 1 : 2;"
            )
        else:
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")
            for i in range(8):
                lines.append(
                    f"            int off{i} = (t+{i})*{npt} + (nodes[t+{i}] - {node_base});"
                )
            lines.append("")
            lines.append("            __m256 fvals = _mm256_set_ps(")
            lines.append(
                f"                fv[fi_d{d}[off7]], fv[fi_d{d}[off6]], fv[fi_d{d}[off5]], fv[fi_d{d}[off4]],"
            )
            lines.append(
                f"                fv[fi_d{d}[off3]], fv[fi_d{d}[off2]], fv[fi_d{d}[off1]], fv[fi_d{d}[off0]]);"
            )
            lines.append("            __m256 ths = _mm256_set_ps(")
            lines.append(
                f"                th_d{d}[off7], th_d{d}[off6], th_d{d}[off5], th_d{d}[off4],"
            )
            lines.append(
                f"                th_d{d}[off3], th_d{d}[off2], th_d{d}[off1], th_d{d}[off0]);"
            )
            lines.append("")
            lines.append(
                f"            __m256i fi_vec = _mm256_set_epi32(fi_d{d}[off7], fi_d{d}[off6], fi_d{d}[off5], fi_d{d}[off4],"
            )
            lines.append(
                f"                                               fi_d{d}[off3], fi_d{d}[off2], fi_d{d}[off1], fi_d{d}[off0]);"
            )
            lines.append(
                "            __m256i fi_eq_0 = _mm256_cmpeq_epi32(fi_vec, _mm256_setzero_si256());"
            )
            lines.append(
                "            __m256 th_eq_0_5 = _mm256_cmp_ps(ths, _mm256_set1_ps(0.5f), _CMP_EQ_OS);"
            )
            lines.append(
                "            __m256i pad_mask = _mm256_and_si256(fi_eq_0, _mm256_castps_si256(th_eq_0_5));"
            )
            lines.append("")
            lines.append(
                f"            __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
            )
            lines.append(
                "            __m256i real_gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
            )
            lines.append(
                "            __m256i gr = _mm256_blendv_epi8(real_gr, _mm256_set1_epi32(f0_branch), pad_mask);"
            )
            lines.append("")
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
                f"            if (fi_d{d}[off] == 0 && th_d{d}[off] == 0.5f) gr = f0_branch;"
            )
            lines.append(
                f"            else gr = (fv[fi_d{d}[off]] {scalar_cmp} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append("        }")

        lines.append("    }")
        lines.append("")

        return lines
