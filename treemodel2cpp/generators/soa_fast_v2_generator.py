"""SoA Fast V2 Generator - Optimized SIMD for depth=3.

Key optimizations over soa_fast:
1. Depth 0: offsets are linear (nodes=0), use SIMD load + gather directly
2. Leaf lookup: use SIMD gather + horizontal add instead of scalar loop
3. Keep nodes in SIMD register (avoid redundant store/load)
4. Use _mm256_i32gather_ps for feature value gathering

Algorithm for depth=3:
```
for each group of 8 trees:
    // Depth 0: nodes = 0, offsets = [t*7 + 0] linear
    base_off = g * 8 * 7  // = g * 56
    // offsets are [base_off, base_off+7, base_off+14, ..., base_off+49]
    offsets0 = _mm256_set_epi32(base_off+49, base_off+42, ..., base_off)  // 7-stride
    fids0 = _mm256_i32gather_epi32(fi, offsets0, 1)  // gather fi[offsets]
    ths0 = _mm256_i32gather_ps(th, offsets0, 4)      // gather th[offsets]
    fvals0 = _mm256_i32gather_ps(fv, fids0, 4)       // gather fv[fids]
    cmp0 = fvals0 > ths0
    nodes = 1 + (cmp & 1)  // nodes ∈ {1, 2}

    // Depth 1: offsets = t*7 + nodes[i]
    // = (g*8+i)*7 + nodes[i] = (g*56 + i*7) + nodes[i]
    base_off1 = _mm256_set_epi32(g*56+49, g*56+42, ..., g*56)
    offsets1 = _mm256_add_epi32(base_off1, nodes)
    fids1 = _mm256_i32gather_epi32(fi, offsets1, 1)
    ths1 = _mm256_i32gather_ps(th, offsets1, 4)
    fvals1 = _mm256_i32gather_ps(fv, fids1, 4)
    cmp1 = fvals1 > ths1
    nodes = nodes*2 + 1 + (cmp1 & 1)  // nodes ∈ {3,4,5,6}

    // Depth 2: same pattern
    offsets2 = _mm256_add_epi32(base_off1, nodes)
    // ... same gather/compare pattern
    nodes = nodes*2 + 1 + (cmp2 & 1)  // nodes ∈ {7..14}

    // Leaf lookup
    leaf_idx = nodes - 7  // ∈ {0..7}
    leaf_off = _mm256_add_epi32(base_leaf_off, leaf_idx)
    // base_leaf_off = [t*8 for t=g*8..g*8+7]
    leaf_vals = _mm256_i32gather_ps(lv, leaf_off, 4)
    sum += horizontal_add(leaf_vals)
```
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


class SoaFastV2Generator(Generator):
    """Optimized SoA generator using full SIMD gather.

    Uses _mm256_i32gather_ps/epi32 for all memory accesses.
    No scalar fallback for the main loop.
    Best for depth <= 6.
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

        # Always use int32_t for fi to enable _mm256_i32gather_epi32 directly
        fi_type = "int32_t"
        fi_scale = 4

        lines = self._generate_header(
            ds_trees, n_trees, max_depth, n_internal, n_leaves, fi_type, fi_scale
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
        fi_scale: int,
    ) -> list[str]:
        ft = self.float_type
        cmp_op = ">=" if self.use_strict_lt else "<="
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"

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

        # Generate flat arrays
        lines.extend(
            self._generate_flat_data(ds_trees, n_trees, n_internal, n_leaves, fi_type)
        )
        lines.append("")

        # Generate predict function
        lines.extend(
            self._generate_predict_simd(
                n_trees,
                max_depth,
                n_internal,
                n_leaves,
                ft,
                cmp_op,
                simd_pred,
                fi_type,
                fi_scale,
            )
        )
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

    def _generate_flat_data(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        n_internal: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        """Generate tree-major flat arrays."""
        ft = self.float_type
        lines: list[str] = []

        fi_flat: list[int] = []
        th_flat: list[float] = []
        lv_flat: list[float] = []

        for ds in ds_trees:
            fi_flat.extend(ds.feat_ids)
            th_flat.extend(ds.thresholds)
            lv_flat.extend(ds.leaf_values)

        # fi array - note: for gather we need int32 indices, so cast at gather time
        lines.append(
            f"alignas(64) static const {fi_type} fi[{n_trees * n_internal}] = {{"
        )
        for i in range(0, len(fi_flat), 20):
            chunk = ", ".join(str(v) for v in fi_flat[i : i + 20])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # th array
        lines.append(f"alignas(64) static const {ft} th[{n_trees * n_internal}] = {{")
        for i in range(0, len(th_flat), 10):
            chunk = ", ".join(_ff(v) for v in th_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # lv array
        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            chunk = ", ".join(_ff(v) for v in lv_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")

        return lines

    def _generate_predict_simd(
        self,
        n_trees: int,
        max_depth: int,
        n_internal: int,
        n_leaves: int,
        ft: str,
        cmp_op: str,
        simd_pred: str,
        fi_type: str,
        fi_scale: int,
    ) -> list[str]:
        """Generate predict function using full SIMD gather path."""
        sfx = "f" if ft == "float" else ""
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"

        # fi gather scale: for uint8_t fi, scale=1; uint16_t scale=2; uint32_t scale=4
        # But we need to cast fi values to int32 first for _mm256_i32gather_ps
        # Actually, _mm256_i32gather_ps uses int32 indices to index into float array
        # fi values are feature indices, used as: fv[fi[off]]
        # So we need: 1) gather fi[off] → fids (int32), 2) gather fv[fids] → fvals

        # For fi with non-int32 types, we need a custom gather
        fi_gather_code = self._get_fi_gather_code(fi_type)

        lines: list[str] = []

        lines.append("/**")
        lines.append(" * Single sample prediction (SoA Fast V2, full SIMD gather).")
        lines.append(" * Uses _mm256_i32gather for all memory accesses.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("")

        n_groups = n_trees // 8
        remainder = n_trees % 8

        if n_groups > 0:
            lines.append("    // SIMD 8-tree parallel (AVX2 gather)")
            lines.append(f"    for (int g = 0; g < {n_groups}; g++) {{")
            lines.append("")

            # Precompute base offsets for the group
            # base_off[lane] = (g*8 + lane) * N_INTERNAL
            # For N_INTERNAL=7: base_off = [g*56, g*56+7, g*56+14, g*56+21, g*56+28, g*56+35, g*56+42, g*56+49]
            # base_leaf_off[lane] = (g*8 + lane) * N_LEAVES
            # For N_LEAVES=8: base_leaf_off = [g*64, g*64+8, ..., g*64+56]
            lines.append("        // Precompute base offsets for this group")
            lines.append("        const int g_base = g * 8;")
            lines.append("        const __m256i base_off = _mm256_set_epi32(")
            off_parts = [f"(g_base + {lane}) * N_INTERNAL" for lane in range(7, -1, -1)]
            lines.append(f"            {', '.join(off_parts)});")
            lines.append("        const __m256i base_leaf_off = _mm256_set_epi32(")
            leaf_parts = [f"(g_base + {lane}) * N_LEAVES" for lane in range(7, -1, -1)]
            lines.append(f"            {', '.join(leaf_parts)});")
            lines.append("")

            # nodes starts at 0 for all lanes
            lines.append("        __m256i nodes = _mm256_set1_epi32(0);")
            lines.append("")

            # Depth traversal
            for d in range(max_depth):
                lines.append(f"        // Depth {d}")
                lines.append("        {")

                # Calculate offsets: base_off + nodes
                lines.append(
                    "            const __m256i offsets = _mm256_add_epi32(base_off, nodes);"
                )
                lines.append("")

                # Gather fi[offsets] → fids
                lines.append("            // Gather feature IDs")
                lines.append(f"            {fi_gather_code}")
                lines.append("")

                # Gather th[offsets] → th_vals
                lines.append("            // Gather thresholds")
                lines.append(
                    "            const __m256 th_vals = _mm256_i32gather_ps(th, offsets, 4);"
                )
                lines.append("")

                # Gather fv[fids] → fvals
                lines.append("            // Gather feature values")
                lines.append(
                    "            const __m256 fvals = _mm256_i32gather_ps(fv, fids, 4);"
                )
                lines.append("")

                # Compare and update nodes
                lines.append("            // Compare: fvals > th_vals (or >=)")
                lines.append(
                    f"            const __m256 cmp = _mm256_cmp_ps(fvals, th_vals, {simd_pred});"
                )
                lines.append(
                    "            const __m256i bit = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                )
                lines.append(
                    "            nodes = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nodes, 1), _mm256_set1_epi32(1)), bit);"
                )
                lines.append("        }")
                lines.append("")

            # Leaf lookup using SIMD gather
            lines.append("        // Leaf lookup: gather leaf values")
            lines.append("        {")
            lines.append("            // leaf_index = nodes - (N_LEAVES - 1)")
            lines.append(
                "            const __m256i leaf_idx = _mm256_sub_epi32(nodes, _mm256_set1_epi32(N_LEAVES - 1));"
            )
            lines.append(
                "            const __m256i leaf_offsets = _mm256_add_epi32(base_leaf_off, leaf_idx);"
            )
            lines.append(
                "            const __m256 leaf_vals = _mm256_i32gather_ps(lv, leaf_offsets, 4);"
            )
            lines.append("")

            # Horizontal add for sum
            lines.append("            // Horizontal add")
            lines.append(
                "            __m256 tmp = _mm256_hadd_ps(leaf_vals, leaf_vals);"
            )
            lines.append("            tmp = _mm256_hadd_ps(tmp, tmp);")
            lines.append("            // Extract low and high 128-bit lanes")
            lines.append("            const __m128 lo = _mm256_castps256_ps128(tmp);")
            lines.append("            const __m128 hi = _mm256_extractf128_ps(tmp, 1);")
            lines.append("            sum += _mm_cvtss_f32(lo) + _mm_cvtss_f32(hi);")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Remainder trees (scalar)
        if remainder > 0:
            lines.append(f"    // Remainder {remainder} trees (scalar)")
            lines.append(f"    for (int t = {n_groups * 8}; t < N_TREES; t++) {{")
            lines.append("        int node = 0;")
            lines.append("")

            for d in range(max_depth):
                lines.append("        {")
                lines.append("            const int off = t * N_INTERNAL + node;")
                lines.append(
                    f"            node = (fv[fi[off]] {cmp_op} th[off]) ? node*2 + 1 : node*2 + 2;"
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

    def _get_fi_gather_code(self, fi_type: str) -> str:
        """Generate code to gather feature IDs from fi array."""
        # fi is always int32_t, so we can use _mm256_i32gather_epi32 directly
        return "const __m256i fids = _mm256_i32gather_epi32(fi, offsets, 4);"
