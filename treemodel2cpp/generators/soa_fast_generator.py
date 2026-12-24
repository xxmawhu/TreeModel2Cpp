"""SoA Fast Generator - Optimized for shallow trees (depth <= 6).

Strategy: Tree-major flat layout + SIMD gather with offset calculation.

Data layout (tree-major, NOT depth-major):
- fi[t*7 + node]: feature ID for tree t, node index in complete binary tree
- th[t*7 + node]: threshold for tree t, node
- lv[t*8 + leaf]: leaf value for tree t, leaf (0-7 for depth=3)

Key optimization vs original SoA:
1. Remove padding detection (8.3% nodes are padding, overhead > benefit)
2. Use tree-major layout: fi[t*N_INTERNAL + node], easier offset calculation
3. Precompute offsets: for depth d, valid node indices are [2^d-1, 2^(d+1)-2]

Algorithm:
For each depth d (0, 1, 2 for depth=3):
  1. Calculate offset for each tree: offset = t * N_INTERNAL + nodes[t]
  2. Gather 8 feature IDs: fi_vec = gather(fi, offsets)  -- need indirect gather
  3. Gather 8 thresholds: th_vec = gather(th, offsets)
  4. Gather 8 feature values: fv_vec = gather_ps(fv, fi_vec, 4)
  5. Compare: cmp = fv_vec > th_vec
  6. Update nodes: nodes = nodes*2 + 1 + (cmp ? 1 : 0)

Problem: Step 2 needs INDIRECT gather (gather from gather indices)
Solution: Use scalar fallback for shallow trees (depth <= 6), or VPERMD trick

Final approach for depth=3:
- Depth 0: nodes[t] = 0, so offset = t*7+0 is linear → use direct load + gather
- Depth 1: nodes[t] ∈ {1,2}, offset ∈ {t*7+1, t*7+2} → near-linear, use scalar fallback
- Depth 2: nodes[t] ∈ {3,4,5,6}, offset scattered → use scalar fallback

Actually, this shows SoA's fundamental limitation: dynamic node indices make SIMD hard.
Better approach: **use oblivious_simd pattern but with ds_tree data**.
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


class SoaFastGenerator(Generator):
    """Optimized SoA generator using tree-major flat layout.

    Removes padding detection overhead, uses simpler SIMD pattern.
    Best for depth <= 6 where code size fits in L2.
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

        # Generate tree-major flat arrays
        lines.extend(
            self._generate_flat_data(ds_trees, n_trees, n_internal, n_leaves, fi_type)
        )
        lines.append("")

        # Generate predict function
        lines.extend(
            self._generate_predict_unrolled(
                n_trees, max_depth, n_internal, n_leaves, ft, scalar_cmp_op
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
        """Generate tree-major flat arrays: fi[], th[], lv[]."""
        ft = self.float_type
        lines: list[str] = []

        # Flatten fi and th (tree-major)
        fi_flat: list[int] = []
        th_flat: list[float] = []
        lv_flat: list[float] = []

        for ds in ds_trees:
            fi_flat.extend(ds.feat_ids)
            th_flat.extend(ds.thresholds)
            lv_flat.extend(ds.leaf_values)

        # Write fi array (chunked by element count to avoid truncation)
        lines.append(
            f"alignas(64) static const {fi_type} fi[{n_trees * n_internal}] = {{"
        )
        for i in range(0, len(fi_flat), 20):
            chunk = ", ".join(str(v) for v in fi_flat[i : i + 20])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # Write th array
        lines.append(f"alignas(64) static const {ft} th[{n_trees * n_internal}] = {{")
        for i in range(0, len(th_flat), 10):
            chunk = ", ".join(_ff(v) for v in th_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # Write lv array
        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            chunk = ", ".join(_ff(v) for v in lv_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")

        return lines

    def _generate_predict_unrolled(
        self,
        n_trees: int,
        max_depth: int,
        n_internal: int,
        n_leaves: int,
        ft: str,
        cmp_op: str,
    ) -> list[str]:
        """Generate predict function - fully unrolled for depth <= 6."""
        sfx = "f" if ft == "float" else ""
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"

        lines: list[str] = []

        lines.append("/**")
        lines.append(" * Single sample prediction (SoA Fast, tree-major flat layout).")
        lines.append(" * Optimized for shallow trees. Fully unrolled depth traversal.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("")

        # SIMD loop for 8-tree groups
        n_groups = n_trees // 8
        remainder = n_trees % 8

        if n_groups > 0:
            lines.append("    // SIMD 8-tree parallel (AVX2)")
            lines.append(f"    for (int g = 0; g < {n_groups}; g++) {{")
            lines.append("        alignas(32) int32_t nodes[8] = {0,0,0,0,0,0,0,0};")
            lines.append("")

            # Fully unrolled depth traversal (depth 0, 1, 2, ...)
            for d in range(max_depth):
                lines.append(f"        // Depth {d}")
                lines.append("        {")

                # Calculate offsets for each tree
                for lane in range(8):
                    lines.append(
                        f"            const int off{lane} = (g*8 + {lane}) * N_INTERNAL + nodes[{lane}];"
                    )

                # Gather feature values and thresholds
                fvs = [f"fv[fi[off{lane}]]" for lane in range(7, -1, -1)]
                ths = [f"th[off{lane}]" for lane in range(7, -1, -1)]

                lines.append(
                    f"            const __m256 fvals = _mm256_set_ps({', '.join(fvs)});"
                )
                lines.append(
                    f"            const __m256 th_vals = _mm256_set_ps({', '.join(ths)});"
                )

                # Compare and update nodes
                lines.append(
                    f"            const __m256 cmp = _mm256_cmp_ps(fvals, th_vals, {simd_pred});"
                )
                lines.append(
                    "            const __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                )
                lines.append(
                    "            __m256i nd = _mm256_load_si256((__m256i*)nodes);"
                )
                lines.append(
                    "            nd = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd, 1), _mm256_set1_epi32(1)), gr);"
                )
                lines.append("            _mm256_store_si256((__m256i*)nodes, nd);")
                lines.append("        }")
                lines.append("")

            # Extract leaf indices and sum values
            lines.append("        // Leaf lookup and sum")
            lines.append("        alignas(32) int32_t li[8];")
            lines.append(
                "        __m256i final_nodes = _mm256_load_si256((__m256i*)nodes);"
            )
            lines.append("        _mm256_store_si256((__m256i*)li, final_nodes);")
            lines.append("        for (int lane = 0; lane < 8; lane++) {")
            lines.append(
                "            sum += lv[(g*8 + lane) * N_LEAVES + li[lane] - (N_LEAVES - 1)];"
            )
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Remainder trees (scalar)
        if remainder > 0:
            lines.append(f"    // Remainder {remainder} trees (scalar)")
            lines.append(f"    for (int t = {n_groups * 8}; t < N_TREES; t++) {{")
            lines.append("        int node = 0;")
            lines.append("        int off;")
            lines.append("")

            # Unrolled scalar traversal
            for d in range(max_depth):
                lines.append("        off = t * N_INTERNAL + node;")
                lines.append(
                    f"        node = (fv[fi[off]] {cmp_op} th[off]) ? node*2 + 1 : node*2 + 2;"
                )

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
