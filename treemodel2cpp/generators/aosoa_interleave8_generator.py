"""AoSoA Interleave-8 Generator - Optimized SIMD gather approach.

Revised strategy: Keep depth-major traversal (like soa_nopad) but use:
1. Interleaved fi/th storage: fi_block[node*8 + lane] for contiguous loads
2. _mm256_i32gather_ps for indirect feature lookup (instead of _mm256_set_ps)
3. No blendv overhead — same tree-parallel traversal as soa_nopad

Key insight: The original soa_nopad bottleneck is _mm256_set_ps (8 scalar loads).
_mm256_i32gather_ps replaces this with a single SIMD gather instruction.
However, vgather on Zen3 has ~20 cycle latency, so we need to check if the
simpler addressing offsets the gather penalty.

Data layout: node-major interleaved
  fi_block[node*8 + lane] = fi for tree (g*8+lane) at node
  th_block[node*8 + lane] = threshold for tree (g*8+lane) at node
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


class AoSoAInterleave8Generator(Generator):
    """AoSoA interleave-8 layout with SIMD gather.

    Uses node-major interleaved memory and vgather for feature lookup.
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
        sfx = "f" if ft == "float" else ""
        n_groups = n_trees // 8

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
            f"constexpr int N_GROUPS = {n_groups};",
            "",
        ]

        # Generate depth-major data arrays (same as soa_nopad)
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

        # Predict function — uses gather for feature value lookup
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp_op = ">=" if self.use_strict_lt else "<="
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"

        lines.append("/**")
        lines.append(" * AoSoA gather-based prediction (depth-major layout + vgather).")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # Depth 0: gather-based approach
        lines.append("    // Depth 0: gather feature indices, then gather values")
        lines.append("    {")
        lines.append("        int t = 0;")
        lines.append("        for (; t + 7 < N_TREES; t += 8) {")
        # Load 8 feature indices for depth-0 (contiguous: fi_d0[t..t+7])
        lines.append(
            "            const __m256i fi_idx = _mm256_loadu_si256((const __m256i*)(fi_d0 + t));"
        )
        # Gather feature values using fi_idx
        if fi_type == "uint8_t":
            lines.append(
                "            const __m256i fi_ext = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(fi_d0 + t)));"
            )
            lines.append(
                "            const __m256 fvals = _mm256_i32gather_ps(fv, fi_ext, 4);"
            )
        elif fi_type == "uint16_t":
            lines.append(
                "            const __m256i fi_ext = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(fi_d0 + t)));"
            )
            lines.append(
                "            const __m256 fvals = _mm256_i32gather_ps(fv, fi_ext, 4);"
            )
        else:
            lines.append(
                "            const __m256 fvals = _mm256_i32gather_ps(fv, fi_idx, 4);"
            )
        # Load thresholds (contiguous)
        lines.append("            const __m256 ths = _mm256_load_ps(&th_d0[t]);")
        lines.append(
            f"            const __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
        )
        lines.append(
            "            const __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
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

        # Depth 1+: gather with offset-based index
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(f"    // Depth {d}: gather-based with offset")
            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")

            # Compute offsets
            for i in range(8):
                lines.append(
                    f"            const int off{i} = (t+{i})*{npt} + (nodes[t+{i}] - {node_base});"
                )

            lines.append("")
            # Load feature indices from scattered offsets
            # Use gather to load fi values: fi_d[d][off0..off7]
            # Need to construct an index vector from the offset scalars
            lines.append("            const __m256i off_vec = _mm256_set_epi32(")
            lines.append(
                "                off7, off6, off5, off4, off3, off2, off1, off0);"
            )

            # Use _mm256_i32gather_ps on fi_d[d] array to get feature values
            # But fi is uint8/uint16, so we need _mm256_i32gather_epi32 or manual
            # Actually, we can just gather the float thresholds directly with off_vec
            # For fi, we need to do scalar gather since fi is not float

            # Simpler: use the offsets to construct fi gather indices
            if fi_type in ("uint8_t", "uint16_t"):
                # For uint8/uint16 fi, do scalar extraction + gather
                lines.append("            __m256 fvals = _mm256_set_ps(")
                lines.append(
                    f"                fv[fi_d{d}[off7]], fv[fi_d{d}[off6]], fv[fi_d{d}[off5]], fv[fi_d{d}[off4]],"
                )
                lines.append(
                    f"                fv[fi_d{d}[off3]], fv[fi_d{d}[off2]], fv[fi_d{d}[off1]], fv[fi_d{d}[off0]]);"
                )
            else:
                # For uint32 fi, can use real gather
                lines.append(
                    f"            const __m256i fi_vec = _mm256_i32gather_epi32((const int*)fi_d{d}, off_vec, 4);"
                )
                lines.append(
                    "            const __m256 fvals = _mm256_i32gather_ps(fv, fi_vec, 4);"
                )

            # Gather thresholds (float array, direct gather)
            lines.append(
                f"            const __m256 ths = _mm256_i32gather_ps(th_d{d}, off_vec, sizeof(float));"
            )
            lines.append("")

            # Compare + update
            lines.append(
                f"            const __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
            )
            lines.append(
                "            const __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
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

        # Leaf sum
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
