"""SoA V4: Bit-Path Node Encoding.

Tracks both nodes[] (for fi/th offset calculation) and bitpath[] (for leaf lookup).
The bitpath accumulation adds 2 SIMD ops/depth (slli + or) but simplifies leaf
lookup (no subtraction). Net: likely neutral or slightly negative due to extra
state tracking. Benchmarking to confirm.

If this fails, the real wins will come from:
- V5: fi broadcast when features are shared in SIMD group
- V6: Sort trees by feature to maximize sharing
- V7: Completely different data layout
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


class SoaBitPathGenerator(Generator):
    """Depth-major SoA with bit-path node encoding (V4)."""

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
            "",
        ]

        # Generate depth-major data arrays (identical to soa_nopad)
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

        # Leaf values array — indexed by bitpath
        # In soa_nopad, leaves are in heap-BFS order. bitpath |= (gr << d) with
        # d=0 being the LSB gives the same index because:
        # After all depths: bitpath = gr_0 + 2*gr_1 + 4*gr_2 + ... (bit d = gr at depth d)
        # Heap leaf index = gr_0 * 2^(D-1) + gr_1 * 2^(D-2) + ... + gr_(D-1) * 2^0
        # These are DIFFERENT (bit order reversed). So we need bit-reversed leaf array.
        # We generate a remapped leaf array: leaf_bp[bitpath] = original leaf.
        lv_flat: list[float] = []
        for ds in ds_trees:
            if ds.max_depth < max_depth:
                fanout = 1 << (max_depth - ds.max_depth)
                for lv_val in ds.leaf_values:
                    lv_flat.extend([lv_val] * fanout)
            else:
                lv_flat.extend(ds.leaf_values)

        # Remap leaves from heap-order to bitpath-order.
        # heap_leaf[j] = leaf at heap position n_internal + j
        # bitpath b = gr_0 | (gr_1<<1) | ... | (gr_{D-1}<<(D-1))
        # heap index j = gr_0 * 2^(D-1) + gr_1 * 2^(D-2) + ... + gr_{D-1}
        # So j = bit_reverse(b, D).
        # leaf_bp[b] = leaf_heap[bit_reverse(b, D)]
        if max_depth > 0:
            lv_bp = [0.0] * len(lv_flat)
            n_leaves_per_tree = n_leaves
            for t in range(n_trees):
                base = t * n_leaves_per_tree
                for b in range(n_leaves_per_tree):
                    # Bit-reverse b with max_depth bits
                    j = 0
                    for bit in range(max_depth):
                        if b & (1 << bit):
                            j |= 1 << (max_depth - 1 - bit)
                    lv_bp[base + b] = lv_flat[base + j]
            lv_flat = lv_bp

        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            chunk = ", ".join(_ff(v) for v in lv_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # === Predict function ===
        lines.append("/**")
        lines.append(" * Single sample prediction (SoA V4 Bit-Path encoding).")
        lines.append(
            " * bitpath |= (gr << d) replaces nodes = 2*nodes+1+gr for leaf lookup."
        )
        lines.append(" * Leaf array is remapped to bitpath order for direct indexing.")
        lines.append(" * Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t bitpath[{n_trees}];")
        lines.append(
            f"    alignas(32) int32_t nodes[{n_trees}];  // needed for offset calc"
        )
        lines.append("")

        # === Depth 0 ===
        lines.append("    // Depth 0: bitpath = gr, nodes = 1 + gr")
        lines.append("    {")
        lines.append("        int t = 0;")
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
        lines.append("            _mm256_store_si256((__m256i*)(bitpath+t), gr);")
        lines.append("        }")
        lines.append("        for (; t < N_TREES; t++) {")
        lines.append(
            f"            int gr = (fv[fi_d0[t]] {depth0_scalar_cmp_op} th_d0[t]) ? 1 : 0;"
        )
        lines.append("            nodes[t] = 1 + gr;")
        lines.append("            bitpath[t] = gr;")
        lines.append("        }")
        lines.append("    }")
        lines.append("")

        # === Depth 1+ ===
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(f"    // Depth {d}: bitpath |= (gr << {d})")
            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")

            # Scalar offset computation (same as V1)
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

            # Update nodes (for next depth offset — same as V1)
            lines.append(
                "            __m256i nd = _mm256_load_si256((__m256i*)(nodes+t));"
            )
            lines.append(
                "            nd = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd, 1), _mm256_set1_epi32(1)), gr);"
            )
            lines.append("            _mm256_store_si256((__m256i*)(nodes+t), nd);")

            # Update bitpath: bitpath |= (gr << d) — NEW vs V1
            lines.append(
                "            __m256i bp = _mm256_load_si256((__m256i*)(bitpath+t));"
            )
            lines.append(
                f"            bp = _mm256_or_si256(bp, _mm256_slli_epi32(gr, {d}));"
            )
            lines.append("            _mm256_store_si256((__m256i*)(bitpath+t), bp);")

            lines.append("        }")
            lines.append("        for (; t < N_TREES; t++) {")
            lines.append(f"            int off = t*{npt} + (nodes[t] - {node_base});")
            lines.append(
                f"            int gr = (fv[fi_d{d}[off]] {scalar_cmp_op} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append(f"            bitpath[t] |= (gr << {d});")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Leaf sum — direct bitpath index
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    for (int t = 0; t < N_TREES; t++)")
        lines.append("        sum += lv[t*N_LEAVES + bitpath[t]];")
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
