"""SoA Depth-Major Feature-Remap Generator.

Extends SoaNoPadGenerator with feature index remapping:
1. Analyze all trees to count feature frequency
2. High-frequency features get low indices (0, 1, 2, ...)
3. At predict() entry: preload needed features into a small rfv[] array
4. fi arrays store remapped indices (0..N_UNIQUE-1)
5. Traversal uses rfv[remapped_fi] — all accesses hit a small contiguous
   array that fits in L1 cache

The preloading loop is O(N_UNIQUE) which for ~50 unique features is ~50 loads,
amortized over 63 node accesses per tree x 1000 trees.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from treemodel2cpp.core.ds_tree import DSTreeData, tree_to_ds
from treemodel2cpp.core.generator import BatchPredictConfig, Generator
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


class SoaFremapGenerator(Generator):
    """Depth-major SoA generator with feature remapping for better L1d cache behavior."""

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

        if max_depth > 12:
            raise ValueError(f"max_depth={max_depth} exceeds limit (12).")

        freq: Counter[int] = Counter()
        for ds in ds_trees:
            freq.update(ds.feat_ids)

        sorted_feats = sorted(freq.keys(), key=lambda f: (-freq[f], f))
        orig_to_remapped = {
            orig: remapped for remapped, orig in enumerate(sorted_feats)
        }
        n_unique = len(sorted_feats)

        if n_unique <= 255:
            fi_type = "uint8_t"
        elif n_unique <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        lines = self._generate_header(
            ds_trees,
            n_trees,
            max_depth,
            n_leaves,
            orig_to_remapped,
            sorted_feats,
            n_unique,
            fi_type,
        )
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        orig_to_remapped: dict[int, int],
        sorted_feats: list[int],
        n_unique: int,
        fi_type: str,
    ) -> list[str]:
        ft = self.float_type
        sfx = "f" if ft == "float" else ""
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp_op = ">=" if self.use_strict_lt else "<="
        depth0_scalar_cmp_op = "<" if self.use_strict_lt else "<="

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
            f"constexpr int MAX_DEPTH = {max_depth};",
            f"constexpr int N_LEAVES = {n_leaves};",
            f"constexpr int N_UNIQUE = {n_unique};",
            "",
        ]

        lines.append(
            f"alignas(64) static const int orig_fi[{n_unique}] = {{{', '.join(str(f) for f in sorted_feats)}}};"
        )
        lines.append("")

        for d in range(max_depth):
            n_nodes_per_tree = 1 << d
            total_nodes = n_trees * n_nodes_per_tree

            fi_d: list[int] = []
            th_d: list[float] = []
            for ds in ds_trees:
                for node_offset in range(n_nodes_per_tree):
                    base_node = (1 << d) - 1
                    node_idx = base_node + node_offset
                    if node_idx < len(ds.feat_ids):
                        orig_fi = ds.feat_ids[node_idx]
                        fi_d.append(orig_to_remapped[orig_fi])
                        th_d.append(ds.thresholds[node_idx])
                    else:
                        fi_d.append(0)
                        th_d.append(0.0)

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

        lv_flat: list[float] = []
        for ds in ds_trees:
            if ds.max_depth < max_depth:
                fanout = 1 << (max_depth - ds.max_depth)
                for lv_val in ds.leaf_values:
                    lv_flat.extend([lv_val] * fanout)
            else:
                lv_flat.extend(ds.leaf_values)

        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            chunk = ", ".join(_ff(v) for v in lv_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        lines.append("/**")
        lines.append(
            " * Single sample prediction (SoA Feature-Remap, depth-major layout)."
        )
        lines.append(
            " * Preloads needed features into a small rfv[] for better L1d cache behavior."
        )
        lines.append(" * Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) {ft} rfv[N_UNIQUE];")
        lines.append("    for (int i = 0; i < N_UNIQUE; i++)")
        lines.append("        rfv[i] = fv[orig_fi[i]];")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        lines.append("    // Depth 0: all trees start at node 0, nodes[t] = 1 or 2")
        lines.append("    {")
        lines.append("        int t = 0;")
        lines.append("        for (; t + 7 < N_TREES; t += 8) {")
        lines.append("            __m256 fvals = _mm256_set_ps(")
        lines.append(
            "                rfv[fi_d0[t+7]], rfv[fi_d0[t+6]], rfv[fi_d0[t+5]], rfv[fi_d0[t+4]],"
        )
        lines.append(
            "                rfv[fi_d0[t+3]], rfv[fi_d0[t+2]], rfv[fi_d0[t+1]], rfv[fi_d0[t+0]]);"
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
            f"            nodes[t] = (rfv[fi_d0[t]] {depth0_scalar_cmp_op} th_d0[t]) ? 1 : 2;"
        )
        lines.append("    }")
        lines.append("")

        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(
                f"    // Depth {d}: nodes[t] in [{node_base}, {node_base * 2 + 1}]"
            )
            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")

            for i in range(8):
                lines.append(
                    f"            int off{i} = (t+{i})*{npt} + (nodes[t+{i}] - {node_base});"
                )

            lines.append("")
            lines.append("            __m256 fvals = _mm256_set_ps(")
            lines.append(
                f"                rfv[fi_d{d}[off7]], rfv[fi_d{d}[off6]], rfv[fi_d{d}[off5]], rfv[fi_d{d}[off4]],"
            )
            lines.append(
                f"                rfv[fi_d{d}[off3]], rfv[fi_d{d}[off2]], rfv[fi_d{d}[off1]], rfv[fi_d{d}[off0]]);"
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
                f"            gr = (rfv[fi_d{d}[off]] {scalar_cmp_op} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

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

        config = BatchPredictConfig(
            func_name="predict_batch",
            predict_call="predict",
            type_expr=ft,
            use_template=False,
            include_vector_overload=True,
            is_static=False,
            has_default_nthreads=True,
            void_nthreads=False,
        )
        lines.append(self._generate_batch_predict(config))
        lines.append("")

        lines.append(f"}}  // namespace {self.namespace}")

        return lines
