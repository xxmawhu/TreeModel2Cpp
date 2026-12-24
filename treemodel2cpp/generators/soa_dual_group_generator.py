"""SoA Dual Group ILP Generator — interleave two SIMD groups for ILP.

Processes two consecutive groups of 8 trees (16 trees total) in lockstep,
interleaving their fi/fv loads so the out-of-order engine can overlap
the load latency chains of both groups.

Key insight: Zen3 has 2 load ports and can track multiple dependency chains
through its out-of-order scheduler. By computing offsets for both groups
before issuing any loads, we potentially enable overlapping execution.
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


class SoaDualGroupGenerator(Generator):
    """Dual-group SIMD generator based on soa_nopad layout with interleaving."""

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

        lines = self._generate_header(ds_trees, n_trees, max_depth, n_leaves, fi_type)
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        ft = self.float_type
        sfx = "f" if ft == "float" else ""
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        # Scalar tail comparison for depth 1+: match SIMD semantics
        # SIMD _CMP_GT_OS: fv > th -> mask bit set -> gr=1 (right)
        # Scalar: gr = (fv > th) ? 1 : 0
        scalar_cmp_op = ">=" if self.use_strict_lt else ">"
        # Depth 0 scalar: nodes[t] = 1 (left) or 2 (right)
        # SIMD: node = 1 + gr, gr=1 when fv > th -> node=2 (right)
        # Scalar: (fv <= th) -> node=1 (left), (fv > th) -> node=2 (right)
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

        # Leaf values array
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

        # Predict function
        lines.append("/**")
        lines.append(" * Single sample prediction (SoA Dual Group ILP).")
        lines.append(
            " * Interleaves two groups of 8 trees for instruction-level parallelism."
        )
        lines.append(" * Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # Depth 0: dual group interleaved
        lines.append("    // Depth 0: dual-group interleaved")
        lines.append("    {")
        lines.append("        int t = 0;")
        lines.append("        for (; t + 15 < N_TREES; t += 16) {")
        # Group A: trees t..t+7
        lines.append("            __m256 fvals_A = _mm256_set_ps(")
        lines.append(
            "                fv[fi_d0[t+7]], fv[fi_d0[t+6]], fv[fi_d0[t+5]], fv[fi_d0[t+4]],"
        )
        lines.append(
            "                fv[fi_d0[t+3]], fv[fi_d0[t+2]], fv[fi_d0[t+1]], fv[fi_d0[t+0]]);"
        )
        # Group B: trees t+8..t+15
        lines.append("            __m256 fvals_B = _mm256_set_ps(")
        lines.append(
            "                fv[fi_d0[t+15]], fv[fi_d0[t+14]], fv[fi_d0[t+13]], fv[fi_d0[t+12]],"
        )
        lines.append(
            "                fv[fi_d0[t+11]], fv[fi_d0[t+10]], fv[fi_d0[t+9]], fv[fi_d0[t+8]]);"
        )
        # Thresholds
        lines.append("            __m256 ths_A = _mm256_load_ps(&th_d0[t]);")
        lines.append("            __m256 ths_B = _mm256_load_ps(&th_d0[t+8]);")
        # Compare both groups
        lines.append(
            f"            __m256 cmp_A = _mm256_cmp_ps(fvals_A, ths_A, {simd_pred});"
        )
        lines.append(
            f"            __m256 cmp_B = _mm256_cmp_ps(fvals_B, ths_B, {simd_pred});"
        )
        # Compute initial node indices for both groups
        lines.append(
            "            __m256i gr_A = _mm256_and_si256(_mm256_castps_si256(cmp_A), _mm256_set1_epi32(1));"
        )
        lines.append(
            "            __m256i gr_B = _mm256_and_si256(_mm256_castps_si256(cmp_B), _mm256_set1_epi32(1));"
        )
        lines.append(
            "            _mm256_store_si256((__m256i*)(nodes+t), _mm256_add_epi32(_mm256_set1_epi32(1), gr_A));"
        )
        lines.append(
            "            _mm256_store_si256((__m256i*)(nodes+t+8), _mm256_add_epi32(_mm256_set1_epi32(1), gr_B));"
        )
        lines.append("        }")
        # Fallback: single 8-tree groups then scalar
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
            f"            nodes[t] = (fv[fi_d0[t]] {depth0_scalar_cmp_op} th_d0[t]) ? 1 : 2;"
        )
        lines.append("    }")
        lines.append("")

        # Depth 1+ — dual group interleaved offset + load
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(f"    // Depth {d}: dual-group interleaved")
            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 15 < N_TREES; t += 16) {")

            # Compute offsets for both groups — interleaved
            for i in range(8):
                lines.append(
                    f"            int offA{i} = (t+{i})*{npt} + (nodes[t+{i}] - {node_base});"
                )
            for i in range(8):
                lines.append(
                    f"            int offB{i} = (t+8+{i})*{npt} + (nodes[t+8+{i}] - {node_base});"
                )
            lines.append("")

            # Group A: gather feature values
            lines.append("            __m256 fvals_A = _mm256_set_ps(")
            lines.append(
                f"                fv[fi_d{d}[offA7]], fv[fi_d{d}[offA6]], fv[fi_d{d}[offA5]], fv[fi_d{d}[offA4]],"
            )
            lines.append(
                f"                fv[fi_d{d}[offA3]], fv[fi_d{d}[offA2]], fv[fi_d{d}[offA1]], fv[fi_d{d}[offA0]]);"
            )
            # Group B: gather feature values
            lines.append("            __m256 fvals_B = _mm256_set_ps(")
            lines.append(
                f"                fv[fi_d{d}[offB7]], fv[fi_d{d}[offB6]], fv[fi_d{d}[offB5]], fv[fi_d{d}[offB4]],"
            )
            lines.append(
                f"                fv[fi_d{d}[offB3]], fv[fi_d{d}[offB2]], fv[fi_d{d}[offB1]], fv[fi_d{d}[offB0]]);"
            )

            # Gather thresholds for both groups
            lines.append("            __m256 ths_A = _mm256_set_ps(")
            lines.append(
                f"                th_d{d}[offA7], th_d{d}[offA6], th_d{d}[offA5], th_d{d}[offA4],"
            )
            lines.append(
                f"                th_d{d}[offA3], th_d{d}[offA2], th_d{d}[offA1], th_d{d}[offA0]);"
            )
            lines.append("            __m256 ths_B = _mm256_set_ps(")
            lines.append(
                f"                th_d{d}[offB7], th_d{d}[offB6], th_d{d}[offB5], th_d{d}[offB4],"
            )
            lines.append(
                f"                th_d{d}[offB3], th_d{d}[offB2], th_d{d}[offB1], th_d{d}[offB0]);"
            )
            lines.append("")

            # Compare both groups
            lines.append(
                f"            __m256 cmp_A = _mm256_cmp_ps(fvals_A, ths_A, {simd_pred});"
            )
            lines.append(
                f"            __m256 cmp_B = _mm256_cmp_ps(fvals_B, ths_B, {simd_pred});"
            )
            lines.append(
                "            __m256i gr_A = _mm256_and_si256(_mm256_castps_si256(cmp_A), _mm256_set1_epi32(1));"
            )
            lines.append(
                "            __m256i gr_B = _mm256_and_si256(_mm256_castps_si256(cmp_B), _mm256_set1_epi32(1));"
            )
            lines.append(
                "            __m256i nd_A = _mm256_load_si256((__m256i*)(nodes+t));"
            )
            lines.append(
                "            __m256i nd_B = _mm256_load_si256((__m256i*)(nodes+t+8));"
            )
            lines.append(
                "            nd_A = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd_A, 1), _mm256_set1_epi32(1)), gr_A);"
            )
            lines.append(
                "            nd_B = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd_B, 1), _mm256_set1_epi32(1)), gr_B);"
            )
            lines.append("            _mm256_store_si256((__m256i*)(nodes+t), nd_A);")
            lines.append("            _mm256_store_si256((__m256i*)(nodes+t+8), nd_B);")
            lines.append("        }")

            # Fallback: single 8-tree groups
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

            # Scalar tail — CORRECTED to match SIMD semantics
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
