"""SoA V5: Feature-Sorted SIMD Groups with fi Broadcast.

Key insight from fi overlap analysis:
- Consecutive grouping: ~7.85 unique fi out of 8 at depth 0 (zero sharing)
- Sorted by root fi: ~2.31 unique fi, 17.7% all-same, 61.3% ≤2 unique

Strategy:
1. Sort trees by root feature index at codegen time
2. At depth 0, emit per-group code: broadcast (if all-same fi) or scatter load
3. At depth 1+, use standard scatter load (fi depends on runtime path)
4. Sorting also improves fi/th cache locality even for scatter loads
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


class SoaFiSortGenerator(Generator):
    """Depth-major SoA with feature-sorted groups and fi broadcast."""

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

        # Sort trees by root feature to maximize SIMD group fi sharing
        sort_order = sorted(range(n_trees), key=lambda i: (ds_trees[i].feat_ids[0], i))
        ds_trees_sorted = [ds_trees[i] for i in sort_order]

        # Collect broadcast stats
        n_groups = n_trees // 8
        n_broadcast = 0
        for g in range(n_groups):
            fis = set(ds_trees_sorted[g * 8 + i].feat_ids[0] for i in range(8))
            if len(fis) == 1:
                n_broadcast += 1

        lines = self._generate_header(
            ds_trees_sorted,
            n_trees,
            max_depth,
            n_leaves,
            fi_type,
            n_broadcast,
            n_groups,
        )
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str,
        n_broadcast: int,
        n_groups: int,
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
            f"// fi broadcast: {n_broadcast}/{n_groups} groups at depth 0",
            "",
        ]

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

        # Leaf values (sorted tree order — sum is commutative)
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
        lines.append(
            " * Single sample prediction (SoA V5: feature-sorted + fi broadcast)."
        )
        lines.append(
            f" * Depth-0 fi broadcast: {n_broadcast}/{n_groups} groups ({100 * n_broadcast / max(n_groups, 1):.0f}%)."
        )
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # === Depth 0: UNROLLED per-group with broadcast ===
        lines.append("    // Depth 0: unrolled groups with fi broadcast optimization")
        n_full_groups = n_trees // 8
        for g in range(n_full_groups):
            t = g * 8
            fis = [ds_trees[t + i].feat_ids[0] for i in range(8)]
            unique_fi = len(set(fis))

            if unique_fi == 1:
                # ALL-SAME: broadcast (1 load + 1 broadcast = ~2 cycles)
                fi_val = fis[0]
                lines.append(f"    {{  // t={t}: broadcast fi={fi_val}")
                lines.append(
                    f"        __m256 fvals = _mm256_broadcast_ss(&fv[{fi_val}]);"
                )
                lines.append(f"        __m256 ths = _mm256_load_ps(&th_d0[{t}]);")
                lines.append(
                    f"        __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
                )
                lines.append(
                    "        __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                )
                lines.append(
                    f"        _mm256_store_si256((__m256i*)(nodes+{t}), _mm256_add_epi32(_mm256_set1_epi32(1), gr));"
                )
                lines.append("    }")
            else:
                # NOT all-same: scatter load (8 loads + set = ~10 cycles)
                lines.append(f"    {{  // t={t}: {unique_fi} unique fi, scatter load")
                lines.append("        __m256 fvals = _mm256_set_ps(")
                lines.append(
                    f"            fv[fi_d0[{t + 7}]], fv[fi_d0[{t + 6}]], fv[fi_d0[{t + 5}]], fv[fi_d0[{t + 4}]],"
                )
                lines.append(
                    f"            fv[fi_d0[{t + 3}]], fv[fi_d0[{t + 2}]], fv[fi_d0[{t + 1}]], fv[fi_d0[{t + 0}]]);"
                )
                lines.append(f"        __m256 ths = _mm256_load_ps(&th_d0[{t}]);")
                lines.append(
                    f"        __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
                )
                lines.append(
                    "        __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                )
                lines.append(
                    f"        _mm256_store_si256((__m256i*)(nodes+{t}), _mm256_add_epi32(_mm256_set1_epi32(1), gr));"
                )
                lines.append("    }")

        # Scalar tail
        t = n_full_groups * 8
        if t < n_trees:
            lines.append(f"    for (int t = {t}; t < N_TREES; t++)")
            lines.append(
                f"        nodes[t] = (fv[fi_d0[t]] {depth0_scalar_cmp_op} th_d0[t]) ? 1 : 2;"
            )
        lines.append("")

        # === Depth 1+ (standard scatter — fi depends on runtime path) ===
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
