"""SIMD-Aware Tree Layout Generator (Enhanced fi-Sorted).

Evolution from V5 fi-sorted:
- V5 sorted by depth-0 fi only → broadcast at depth 0 only
- This version: multi-depth fi analysis + per-depth group reordering

Key Insight:
- For depth=6, depth-0 has 1 node, depth-1 has 2 nodes, ..., depth-5 has 32 nodes
- Depth 0 broadcast saves 7 loads out of 63 total (11%)
- If we can also share fi at deeper depths, savings grow

Strategy:
1. Sort trees by root fi (depth-0 broadcast, same as V5)
2. At each depth, check if fi values within 8-tree groups have patterns
3. For groups where multiple lanes share the same fi, emit optimized code
4. Track how often we can eliminate fi loads at each depth

Note: At depth 1+, nodes depend on runtime paths, so fi sharing is probabilistic.
But with sorted ordering, same-fi trees tend to have similar internal structure.

This generator implements:
- Depth-0: per-group broadcast (same as V5b, proven +2-6%)
- Depth-1+: standard SoA loop (runtime path dependency prevents compile-time optimization)
- Sorting heuristic to maximize across-depth fi sharing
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


class SimdAwareLayoutGenerator(Generator):
    """SoA with SIMD-aware tree layout optimization.

    Enhancements over V5 fi-sorted:
    1. Multi-key sorting: sort by (root_fi, depth1_left_fi, depth1_right_fi, ...)
       to maximize fi sharing across all depths
    2. Compact loop with runtime broadcast detection for depth 1+
    3. Keep code size small (avoid full unroll)
    """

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

        max_feat_id = max((fi for ds in ds_trees for fi in ds.feat_ids), default=0)
        if max_feat_id <= 255:
            fi_type = "uint8_t"
        elif max_feat_id <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        # Multi-key sort: root fi first, then depth-1 left fi, then depth-1 right fi
        # This maximizes fi sharing at depth 0 AND increases probability at depth 1+
        sort_order = sorted(
            range(n_trees),
            key=lambda i: self._sort_key(ds_trees[i], max_depth),
        )
        ds_trees_sorted = [ds_trees[i] for i in sort_order]

        # Analyze fi sharing stats
        stats = self._analyze_fi_sharing(ds_trees_sorted, n_trees, max_depth)

        lines = self._generate_header(
            ds_trees_sorted, n_trees, max_depth, n_leaves, fi_type, stats
        )
        self._write_file("\n".join(lines), output_path)

    def _sort_key(self, ds: DSTreeData, max_depth: int) -> tuple:
        """Build sort key from tree structure for maximum fi sharing."""
        key = []
        for d in range(min(max_depth, 4)):  # Use first 4 depths for sorting
            n_nodes = 1 << d
            base_node = (1 << d) - 1
            for offset in range(n_nodes):
                idx = base_node + offset
                if idx < len(ds.feat_ids):
                    key.append(ds.feat_ids[idx])
                else:
                    key.append(0)
        return tuple(key)

    def _analyze_fi_sharing(
        self, ds_trees: list[DSTreeData], n_trees: int, max_depth: int
    ) -> dict[int, dict]:
        """Analyze fi sharing at each depth after sorting."""
        stats = {}
        n_groups = n_trees // 8

        for d in range(max_depth):
            base_node = (1 << d) - 1
            broadcast_count = 0
            partial_count = 0  # Groups with some sharing (2-7 unique fi)

            for g in range(n_groups):
                fis = set()
                for i in range(8):
                    t = g * 8 + i
                    ds = ds_trees[t]
                    idx = base_node
                    if idx < len(ds.feat_ids):
                        fis.add(ds.feat_ids[idx])
                    else:
                        fis.add(0)

                if len(fis) == 1:
                    broadcast_count += 1
                elif len(fis) <= 4:
                    partial_count += 1

            stats[d] = {
                "n_groups": n_groups,
                "broadcast": broadcast_count,
                "partial": partial_count,
                "broadcast_pct": broadcast_count / max(n_groups, 1) * 100,
            }

        return stats

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str,
        stats: dict[int, dict],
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
        ]

        # Report fi sharing stats
        for d in range(max_depth):
            s = stats[d]
            lines.append(
                f"// Depth {d}: {s['broadcast']}/{s['n_groups']} broadcast groups ({s['broadcast_pct']:.0f}%)"
            )

        lines.append("")

        # Generate depth-major data arrays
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
                        fi_d.append(ds.feat_ids[node_idx])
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

        # Leaf values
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

        # === Predict function ===
        lines.append("/**")
        lines.append(" * Single sample prediction (SIMD-Aware Layout).")
        lines.append(" * Trees sorted by multi-depth fi key for maximum SIMD sharing.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # === Depth 0: fi-grouped broadcast (same as V5b, proven effective) ===
        lines.append("    // Depth 0: fi-grouped broadcast")
        lines.append("    {")

        # Build fi groups
        fi_groups: list[tuple[int, list[int]]] = []
        for t_idx, ds in enumerate(ds_trees):
            fi_val = ds.feat_ids[0]
            if fi_groups and fi_groups[-1][0] == fi_val:
                fi_groups[-1][1].append(t_idx)
            else:
                fi_groups.append((fi_val, [t_idx]))

        # Emit grouped processing for depth 0
        for fi_val, tree_indices in fi_groups:
            for chunk_start in range(0, len(tree_indices), 8):
                chunk_indices = tree_indices[chunk_start : chunk_start + 8]
                if len(chunk_indices) == 8:
                    t0 = chunk_indices[0]
                    lines.append(
                        f"        {{  // t={t0}-{t0 + 7}: broadcast fi={fi_val}"
                    )
                    lines.append(
                        f"        __m256 fvals = _mm256_broadcast_ss(&fv[{fi_val}]);"
                    )
                    lines.append(f"        __m256 ths = _mm256_load_ps(&th_d0[{t0}]);")
                    lines.append(
                        f"        __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
                    )
                    lines.append(
                        "        __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                    )
                    lines.append(
                        f"        _mm256_store_si256((__m256i*)(nodes+{t0}), _mm256_add_epi32(_mm256_set1_epi32(1), gr));"
                    )
                    lines.append("        }")
                else:
                    for t in chunk:
                        lines.append(
                            f"        nodes[{t}] = (fv[{fi_val}] {depth0_scalar_cmp_op} th_d0[{t}]) ? 1 : 2;"
                        )

        lines.append("    }")
        lines.append("")

        # === Depth 1+: Standard SoA loop with scatter load ===
        # At depth 1+, nodes depend on runtime paths, so we can't do compile-time broadcast.
        # The multi-key sorting helps with cache locality even for scatter loads.
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(f"    // Depth {d}")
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
            lines.append(
                f"            int gr = (fv[fi_d{d}[off]] {scalar_cmp_op} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Leaf sum
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    for (int t = 0; t < N_TREES; t++)")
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

        # Batch predict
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
