"""SoA Lazy Feature Evaluation Generator (A8).

Key optimization: Eliminate indirect addressing chain by per-SIMD-group feature caching.

Phase 1 (Offline analysis):
- For each SIMD group (8 trees), extract all unique feature IDs
- Build compact mapping: original_fi -> compact_idx (0, 1, 2, ...)
- Generate feat_map[g] and fi_compact[d][off] arrays

Phase 2 (Runtime):
- Before traversing each group, preload cached_fv from fv using feat_map
- During traversal: cached_fv[fi_compact[off]] instead of fv[fi[off]]
- cached_fv is small (~20-30 floats), fits in L1 cache
- compact_idx is contiguous, high cache line hit rate

Benefits:
- Eliminates fv[fi[off]] double-indirect addressing dependency chain
- Zen3 has 2 loads/cycle limit; this reduces load pressure
- cached_fv access is contiguous, prefetch-friendly
"""

from __future__ import annotations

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


class SoaLazyFeatGenerator(Generator):
    """Depth-major SoA generator with per-group lazy feature evaluation."""

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        group_size: int = 8,
    ):
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt
        self.group_size = group_size

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        ds_trees = [tree_to_ds(t) for t in trees]
        n_trees = len(ds_trees)
        max_depth = max(ds.max_depth for ds in ds_trees) if ds_trees else 0
        n_leaves = 1 << max_depth

        if max_depth > 12:
            raise ValueError(f"max_depth={max_depth} exceeds limit (12).")

        n_groups = (n_trees + self.group_size - 1) // self.group_size

        group_feat_info = self._analyze_group_features(ds_trees, n_groups, max_depth)

        lines = self._generate_header(
            ds_trees,
            n_trees,
            max_depth,
            n_leaves,
            n_groups,
            group_feat_info,
        )
        self._write_file("\n".join(lines), output_path)

    def _analyze_group_features(
        self,
        ds_trees: list[DSTreeData],
        n_groups: int,
        max_depth: int,
    ) -> list[dict]:
        group_feat_info = []
        for g in range(n_groups):
            tree_start = g * self.group_size
            tree_end = min(tree_start + self.group_size, len(ds_trees))
            group_trees = ds_trees[tree_start:tree_end]

            all_feats: set[int] = set()
            for ds in group_trees:
                all_feats.update(ds.feat_ids)

            sorted_feats = sorted(all_feats)
            orig_to_compact = {
                orig: compact for compact, orig in enumerate(sorted_feats)
            }
            n_unique = len(sorted_feats)

            group_feat_info.append(
                {
                    "tree_start": tree_start,
                    "tree_end": tree_end,
                    "n_trees_in_group": tree_end - tree_start,
                    "feat_map": sorted_feats,
                    "orig_to_compact": orig_to_compact,
                    "n_unique": n_unique,
                }
            )

        return group_feat_info

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        n_groups: int,
        group_feat_info: list[dict],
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
            f"constexpr int N_GROUPS = {n_groups};",
            f"constexpr int GROUP_SIZE = {self.group_size};",
            "",
        ]

        max_unique_feats = max(g["n_unique"] for g in group_feat_info)
        fi_type = (
            "uint8_t"
            if max_unique_feats <= 255
            else "uint16_t"
            if max_unique_feats <= 65535
            else "uint32_t"
        )

        for g, ginfo in enumerate(group_feat_info):
            feat_map = ginfo["feat_map"]
            n_unique = ginfo["n_unique"]
            lines.append(
                f"alignas(64) static const int feat_map_g{g}[{n_unique}] = {{{', '.join(str(f) for f in feat_map)}}};"
            )

        for d in range(max_depth):
            n_nodes_per_tree = 1 << d

            for g, ginfo in enumerate(group_feat_info):
                tree_start = ginfo["tree_start"]
                tree_end = ginfo["tree_end"]
                n_trees_in_group = ginfo["n_trees_in_group"]
                orig_to_compact = ginfo["orig_to_compact"]

                total_nodes = n_trees_in_group * n_nodes_per_tree

                fi_compact: list[int] = []
                th_d: list[float] = []
                for t_idx in range(n_trees_in_group):
                    ds = ds_trees[tree_start + t_idx]
                    for node_offset in range(n_nodes_per_tree):
                        base_node = (1 << d) - 1
                        node_idx = base_node + node_offset
                        if node_idx < len(ds.feat_ids):
                            orig_fi = ds.feat_ids[node_idx]
                            fi_compact.append(orig_to_compact[orig_fi])
                            th_d.append(ds.thresholds[node_idx])
                        else:
                            fi_compact.append(0)
                            th_d.append(0.0)

                lines.append(
                    f"alignas(64) static const {fi_type} fi_compact_g{g}_d{d}[{total_nodes}] = {{"
                )
                for i in range(0, len(fi_compact), 20):
                    chunk = ", ".join(str(v) for v in fi_compact[i : i + 20])
                    lines.append(f"    {chunk},")
                lines.append("};")

                lines.append(
                    f"alignas(64) static const {ft} th_g{g}_d{d}[{total_nodes}] = {{"
                )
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
            " * Single sample prediction (SoA Lazy Feature Eval, per-group caching)."
        )
        lines.append(
            " * Preloads features per SIMD group, eliminating indirect addressing."
        )
        lines.append(" * Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("")

        for g, ginfo in enumerate(group_feat_info):
            tree_start = ginfo["tree_start"]
            tree_end = ginfo["tree_end"]
            n_trees_in_group = ginfo["n_trees_in_group"]
            n_unique = ginfo["n_unique"]

            lines.append(
                f"    // Group {g}: trees {tree_start}-{tree_end - 1}, {n_unique} unique features"
            )
            lines.append("    {")
            lines.append(f"        alignas(32) {ft} cached_fv[{n_unique}];")
            lines.append(f"        for (int i = 0; i < {n_unique}; i++)")
            lines.append(f"            cached_fv[i] = fv[feat_map_g{g}[i]];")

            for d in range(max_depth):
                n_nodes_per_tree = 1 << d
                node_base = (1 << d) - 1

                lines.append(f"        // Depth {d}")
                if d == 0:
                    lines.append("        {")
                    lines.append("            int t = 0;")
                    simd_limit = min(n_trees_in_group, self.group_size)

                    if simd_limit >= 8:
                        lines.append(
                            f"            for (; t + 7 < {simd_limit}; t += 8) {{"
                        )
                        lines.append("                __m256 fvals = _mm256_set_ps(")
                        lines.append(
                            f"                    cached_fv[fi_compact_g{g}_d0[t+7]], cached_fv[fi_compact_g{g}_d0[t+6]],"
                        )
                        lines.append(
                            f"                    cached_fv[fi_compact_g{g}_d0[t+5]], cached_fv[fi_compact_g{g}_d0[t+4]],"
                        )
                        lines.append(
                            f"                    cached_fv[fi_compact_g{g}_d0[t+3]], cached_fv[fi_compact_g{g}_d0[t+2]],"
                        )
                        lines.append(
                            f"                    cached_fv[fi_compact_g{g}_d0[t+1]], cached_fv[fi_compact_g{g}_d0[t+0]]);"
                        )
                        lines.append(
                            f"                __m256 ths = _mm256_load_ps(&th_g{g}_d0[t]);"
                        )
                        lines.append(
                            f"                __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
                        )
                        lines.append(
                            "                __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                        )
                        lines.append(
                            "                __m256i nd = _mm256_add_epi32(_mm256_set1_epi32(1), gr);"
                        )
                        lines.append(
                            f"                _mm256_store_si256((__m256i*)(nodes + {tree_start} + t), nd);"
                        )
                        lines.append("            }")

                    lines.append(f"            for (; t < {simd_limit}; t++)")
                    lines.append(
                        f"                nodes[{tree_start}+t] = (cached_fv[fi_compact_g{g}_d0[t]] {depth0_scalar_cmp_op} th_g{g}_d0[t]) ? 1 : 2;"
                    )
                    lines.append("        }")
                else:
                    npt = 1 << d
                    lines.append("        {")
                    lines.append("            int t = 0;")
                    simd_limit = min(n_trees_in_group, self.group_size)

                    if simd_limit >= 8:
                        lines.append(
                            f"            for (; t + 7 < {simd_limit}; t += 8) {{"
                        )
                        for i in range(8):
                            lines.append(
                                f"                int off{i} = (t+{i})*{npt} + (nodes[{tree_start}+t+{i}] - {node_base});"
                            )
                        lines.append("                __m256 fvals = _mm256_set_ps(")
                        lines.append(
                            f"                    cached_fv[fi_compact_g{g}_d{d}[off7]], cached_fv[fi_compact_g{g}_d{d}[off6]],"
                        )
                        lines.append(
                            f"                    cached_fv[fi_compact_g{g}_d{d}[off5]], cached_fv[fi_compact_g{g}_d{d}[off4]],"
                        )
                        lines.append(
                            f"                    cached_fv[fi_compact_g{g}_d{d}[off3]], cached_fv[fi_compact_g{g}_d{d}[off2]],"
                        )
                        lines.append(
                            f"                    cached_fv[fi_compact_g{g}_d{d}[off1]], cached_fv[fi_compact_g{g}_d{d}[off0]]);"
                        )
                        lines.append("                __m256 ths = _mm256_set_ps(")
                        lines.append(
                            f"                    th_g{g}_d{d}[off7], th_g{g}_d{d}[off6], th_g{g}_d{d}[off5], th_g{g}_d{d}[off4],"
                        )
                        lines.append(
                            f"                    th_g{g}_d{d}[off3], th_g{g}_d{d}[off2], th_g{g}_d{d}[off1], th_g{g}_d{d}[off0]);"
                        )
                        lines.append(
                            f"                __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
                        )
                        lines.append(
                            "                __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                        )
                        lines.append(
                            f"                __m256i nd = _mm256_load_si256((__m256i*)(nodes + {tree_start} + t));"
                        )
                        lines.append(
                            "                nd = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd, 1), _mm256_set1_epi32(1)), gr);"
                        )
                        lines.append(
                            f"                _mm256_store_si256((__m256i*)(nodes + {tree_start} + t), nd);"
                        )
                        lines.append("            }")

                    lines.append(f"            for (; t < {simd_limit}; t++) {{")
                    lines.append(
                        f"                int off = t*{npt} + (nodes[{tree_start}+t] - {node_base});"
                    )
                    lines.append(
                        f"                int gr = (cached_fv[fi_compact_g{g}_d{d}[off]] {scalar_cmp_op} th_g{g}_d{d}[off]) ? 1 : 0;"
                    )
                    lines.append(
                        f"                nodes[{tree_start}+t] = 2*nodes[{tree_start}+t] + 1 + gr;"
                    )
                    lines.append("            }")
                    lines.append("        }")

            lines.append(f"        // Leaf sum for group {g}")
            lines.append(f"        for (int t = 0; t < {n_trees_in_group}; t++)")
            lines.append(
                f"            sum += lv[({tree_start}+t)*N_LEAVES + nodes[{tree_start}+t] - (N_LEAVES - 1)];"
            )
            lines.append("    }")
            lines.append("")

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

    def get_group_stats(self, group_feat_info: list[dict]) -> str:
        stats_lines = []
        stats_lines.append("Group Feature Statistics:")
        stats_lines.append(f"  Total groups: {len(group_feat_info)}")
        stats_lines.append(f"  Group size: {self.group_size} trees")
        for g, ginfo in enumerate(group_feat_info):
            stats_lines.append(
                f"  Group {g}: trees {ginfo['tree_start']}-{ginfo['tree_end'] - 1}, "
                f"unique_feats={ginfo['n_unique']}"
            )
        avg_unique = sum(g["n_unique"] for g in group_feat_info) / len(group_feat_info)
        stats_lines.append(f"  Average unique features per group: {avg_unique:.1f}")
        return "\n".join(stats_lines)
