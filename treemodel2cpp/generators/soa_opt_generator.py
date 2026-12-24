"""SoA Optimized Generator — register-based SIMD for depth=3.

Key optimizations over soa_fast:
1. Nodes kept in __m256i register across all depths (no store/load between depths)
2. Induction variable for base offset (no multiply per group)
3. No stack alloc for nodes (use _mm256_setzero_si256)
4. SIMD leaf lookup with horizontal add (replace scalar loop)
5. Tree-major flat layout (same data as soa_fast)

Performance target: < 2.0 ns/tree (2x faster than branch_free 3.47)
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
    """Format float as C++ literal."""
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


class SoaOptGenerator(Generator):
    """Optimized SoA generator with register-based node tracking.

    Eliminates all nodes store/load, scalar offset multiplies, and stack alloc overhead.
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
        n_internal = (1 << max_depth) - 1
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

        lines = self._generate_header(
            ds_trees, n_trees, max_depth, n_internal, n_leaves, fi_type
        )
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_internal: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        ft = self.float_type
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp_op = ">=" if self.use_strict_lt else "<="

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
            f"constexpr int N_INTERNAL = {n_internal};",
            f"constexpr int N_LEAVES = {n_leaves};",
            "",
        ]

        lines.extend(
            self._generate_flat_data(ds_trees, n_trees, n_internal, n_leaves, fi_type)
        )
        lines.append("")

        lines.extend(
            self._generate_predict_opt(
                n_trees, max_depth, n_internal, n_leaves, ft, scalar_cmp_op, simd_pred
            )
        )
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

    def _generate_flat_data(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        n_internal: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        """Generate tree-major flat arrays (same layout as soa_fast)."""
        ft = self.float_type
        lines: list[str] = []

        fi_flat: list[int] = []
        th_flat: list[float] = []
        lv_flat: list[float] = []

        for ds in ds_trees:
            fi_flat.extend(ds.feat_ids)
            th_flat.extend(ds.thresholds)
            lv_flat.extend(ds.leaf_values)

        lines.append(
            f"alignas(64) static const {fi_type} fi[{n_trees * n_internal}] = {{"
        )
        for i in range(0, len(fi_flat), 20):
            chunk = ", ".join(str(v) for v in fi_flat[i : i + 20])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        lines.append(f"alignas(64) static const {ft} th[{n_trees * n_internal}] = {{")
        for i in range(0, len(th_flat), 10):
            chunk = ", ".join(_ff(v) for v in th_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            chunk = ", ".join(_ff(v) for v in lv_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")

        return lines

    def _generate_predict_opt(
        self,
        n_trees: int,
        max_depth: int,
        n_internal: int,
        n_leaves: int,
        ft: str,
        scalar_cmp_op: str,
        simd_pred: str,
    ) -> list[str]:
        """Generate optimized predict with register-based nodes.

        Key architecture:
        - tree_base vector: [g*56, g*56+7, ..., g*56+49] (precomputed once per group)
        - tree_leaf_base vector: [g*64, g*64+8, ..., g*64+56]
        - nodes vector: tracked in __m256i register, updated in place
        - offset[i] = tree_base[i] + nodes[i]  (SIMD add per depth)
        - None of the scalar offset calc + store/load overhead of soa_fast
        """
        sfx = "f" if ft == "float" else ""
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"

        n_groups = n_trees // 8
        remainder_start = n_groups * 8

        # Precompute stride constants
        stride_internal = 8 * n_internal  # = 8 * 7 = 56 for depth=3
        stride_leaf = 8 * n_leaves  # = 8 * 8 = 64 for depth=3

        lines: list[str] = []

        lines.append("/**")
        lines.append(
            " * Single sample prediction (SoA Optimized, register-based SIMD)."
        )
        lines.append(
            " * Nodes tracked in __m256i register, no store/load between depths."
        )
        lines.append(
            " * Uses induction variable for base offsets (no multiply per group)."
        )
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("")

        if n_groups > 0:
            lines.append("    // === SIMD 8-tree parallel (AVX2, register-based) ===")
            lines.append("")

            # Precompute constant vectors
            # tree_base_inc[i] = i * N_INTERNAL for i=0..7
            inc_parts = ", ".join(str(i * n_internal) for i in range(7, -1, -1))
            lines.append("    // Constant: lane increments for tree base offsets")
            lines.append(
                f"    const __m256i vs_internal = _mm256_set_epi32({inc_parts});"
            )

            # tree_leaf_inc[i] = i * N_LEAVES for i=0..7
            leaf_inc_parts = ", ".join(str(i * n_leaves) for i in range(7, -1, -1))
            lines.append(
                f"    const __m256i vs_leaf_inc = _mm256_set_epi32({leaf_inc_parts});"
            )
            lines.append("    const __m256i vs_one = _mm256_set1_epi32(1);")
            lines.append(
                "    const __m256i vs_nleaves_m1 = _mm256_set1_epi32(N_LEAVES - 1);"
            )
            lines.append("")

            # Main loop with induction variable
            lines.append(f"    int g_base = 0;  // induction = g * {stride_internal}")
            lines.append(f"    int g_leaf_base = 0;  // induction = g * {stride_leaf}")
            lines.append(f"    for (int g = 0; g < {n_groups}; g++) {{")
            lines.append("")

            # Compute tree_base and tree_leaf_base for this group
            lines.append("        // tree_base[i] = g_base + i * N_INTERNAL")
            lines.append("        const __m256i vb_base = _mm256_set1_epi32(g_base);")
            lines.append(
                "        const __m256i tree_base = _mm256_add_epi32(vb_base, vs_internal);"
            )
            lines.append(
                "        const __m256i vb_leaf = _mm256_set1_epi32(g_leaf_base);"
            )
            lines.append(
                "        const __m256i tree_leaf_base = _mm256_add_epi32(vb_leaf, vs_leaf_inc);"
            )
            lines.append("")

            # Nodes start at 0 (all lanes)
            lines.append("        // nodes[0..7] start at 0, tracked in register")
            lines.append("        __m256i nodes = _mm256_setzero_si256();")
            lines.append("")

            # Generate each depth level
            for d in range(max_depth):
                lines.append(f"        // --- Depth {d} ---")
                lines.append("        {")

                # offset[i] = tree_base[i] + nodes[i]
                lines.append(
                    "            const __m256i offsets = _mm256_add_epi32(tree_base, nodes);"
                )
                # Extract 8 scalar offsets for _mm256_set_ps
                lines.append(
                    "            const int off0 = _mm256_extract_epi32(offsets, 0);"
                )
                lines.append(
                    "            const int off1 = _mm256_extract_epi32(offsets, 1);"
                )
                lines.append(
                    "            const int off2 = _mm256_extract_epi32(offsets, 2);"
                )
                lines.append(
                    "            const int off3 = _mm256_extract_epi32(offsets, 3);"
                )
                lines.append(
                    "            const int off4 = _mm256_extract_epi32(offsets, 4);"
                )
                lines.append(
                    "            const int off5 = _mm256_extract_epi32(offsets, 5);"
                )
                lines.append(
                    "            const int off6 = _mm256_extract_epi32(offsets, 6);"
                )
                lines.append(
                    "            const int off7 = _mm256_extract_epi32(offsets, 7);"
                )
                lines.append("")

                # Gather feature values and thresholds
                lines.append("            const __m256 fvals = _mm256_set_ps(")
                lines.append(
                    "                fv[fi[off7]], fv[fi[off6]], fv[fi[off5]], fv[fi[off4]],"
                )
                lines.append(
                    "                fv[fi[off3]], fv[fi[off2]], fv[fi[off1]], fv[fi[off0]]);"
                )
                lines.append("            const __m256 th_vals = _mm256_set_ps(")
                lines.append("                th[off7], th[off6], th[off5], th[off4],")
                lines.append("                th[off3], th[off2], th[off1], th[off0]);")
                lines.append("")

                # Compare and update nodes (in register, no store/load!)
                lines.append(
                    f"            const __m256 cmp = _mm256_cmp_ps(fvals, th_vals, {simd_pred});"
                )
                lines.append(
                    "            const __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), vs_one);"
                )
                lines.append(
                    "            nodes = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nodes, 1), vs_one), gr);"
                )
                lines.append("        }")
                lines.append("")

            # Leaf lookup: SIMD gather + horizontal add
            lines.append("        // --- Leaf lookup (SIMD) ---")
            lines.append("        {")
            lines.append("            // leaf_idx = nodes - (N_LEAVES - 1)")
            lines.append(
                "            const __m256i leaf_idx = _mm256_sub_epi32(nodes, vs_nleaves_m1);"
            )
            lines.append(
                "            const __m256i leaf_offs = _mm256_add_epi32(tree_leaf_base, leaf_idx);"
            )
            # Extract scalar offsets for _mm256_set_ps (same pattern as above)
            lines.append(
                "            const int lo0 = _mm256_extract_epi32(leaf_offs, 0);"
            )
            lines.append(
                "            const int lo1 = _mm256_extract_epi32(leaf_offs, 1);"
            )
            lines.append(
                "            const int lo2 = _mm256_extract_epi32(leaf_offs, 2);"
            )
            lines.append(
                "            const int lo3 = _mm256_extract_epi32(leaf_offs, 3);"
            )
            lines.append(
                "            const int lo4 = _mm256_extract_epi32(leaf_offs, 4);"
            )
            lines.append(
                "            const int lo5 = _mm256_extract_epi32(leaf_offs, 5);"
            )
            lines.append(
                "            const int lo6 = _mm256_extract_epi32(leaf_offs, 6);"
            )
            lines.append(
                "            const int lo7 = _mm256_extract_epi32(leaf_offs, 7);"
            )
            lines.append("            const __m256 leaf_vals = _mm256_set_ps(")
            lines.append("                lv[lo7], lv[lo6], lv[lo5], lv[lo4],")
            lines.append("                lv[lo3], lv[lo2], lv[lo1], lv[lo0]);")
            lines.append("")
            lines.append("            // Horizontal add: sum of 8 float lanes")
            lines.append(
                "            __m256 tmp = _mm256_hadd_ps(leaf_vals, leaf_vals);"
            )
            lines.append("            tmp = _mm256_hadd_ps(tmp, tmp);")
            lines.append("            const __m128 lo = _mm256_castps256_ps128(tmp);")
            lines.append("            const __m128 hi = _mm256_extractf128_ps(tmp, 1);")
            lines.append("            sum += _mm_cvtss_f32(lo) + _mm_cvtss_f32(hi);")
            lines.append("        }")
            lines.append("")

            # Advance induction variables
            lines.append(f"        g_base += {stride_internal};  // += 8 * N_INTERNAL")
            lines.append(f"        g_leaf_base += {stride_leaf};  // += 8 * N_LEAVES")
            lines.append("    }")
            lines.append("")

        # Remainder trees (scalar)
        remainder = n_trees - remainder_start
        if remainder > 0:
            lines.append(f"    // === Remainder {remainder} trees (scalar) ===")
            lines.append(f"    for (int t = {remainder_start}; t < N_TREES; t++) {{")
            lines.append("        int node = 0;")
            lines.append("")
            for d in range(max_depth):
                lines.append("        {")
                lines.append("            const int off = t * N_INTERNAL + node;")
                lines.append(
                    f"            node = (fv[fi[off]] {scalar_cmp_op} th[off]) ? node*2 + 1 : node*2 + 2;"
                )
                lines.append("        }")
            lines.append("")
            lines.append("        sum += lv[t * N_LEAVES + node - (N_LEAVES - 1)];")
            lines.append("    }")
            lines.append("")

        lines.append("    return sum;")
        lines.append("}")
        lines.append("")

        # Vector overload
        lines.append(f"inline {ft} predict(const std::vector<{ft}>& fv) {{")
        lines.append("    return predict(fv.data(), fv.size());")
        lines.append("}")
        lines.append("")

        # Array overload
        lines.append("template <size_t N>")
        lines.append(f"inline {ft} predict(const std::array<{ft}, N>& fv) {{")
        lines.append("    return predict(fv.data(), N);")
        lines.append("}")

        return lines
