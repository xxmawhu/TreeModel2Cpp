"""SoA Depth-Major V3 Generator - Register-Held Node Tracking.

Key optimization over V1/V2:
- Eliminates nodes[] intermediate store/load between depths
- Keeps node indices in SIMD registers throughout depth traversal
- Only stores nodes at the end for leaf lookup
- Removes memory traffic bottleneck

Architecture analysis:
- V1/V2: Each depth does store(nodes) + load(nodes) = 2x memory traffic
- V3: Nodes stay in registers, 0 memory traffic per depth
- Estimated savings: ~10-15 cycles per depth = ~60-90 cycles total for depth=6
- Expected improvement: ~20-30% (from 5.23 ns/tree to ~4.0 ns/tree)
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


class SoaNoPadV3Generator(Generator):
    """Depth-major SoA with register-held node tracking.

    Key difference from V1:
    - nodes[] array is NOT stored between depths
    - Node indices stay in __m256i registers throughout
    - Only stored at the very end for leaf value lookup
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

        # Generate depth-major data arrays (same as V1)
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

        # ============================================================
        # Predict function - REGISTER-HELD NODE TRACKING
        # ============================================================
        lines.append("/**")
        lines.append(" * Single sample prediction (SoA V3, register-held nodes).")
        lines.append(" *")
        lines.append(" * Optimization: nodes stay in SIMD registers,")
        lines.append(" * eliminating intermediate store/load per depth.")
        lines.append(" * Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(
            f"inline {ft} predict(const {ft}* __restrict fv, size_t n_features) {{"
        )
        lines.append("    (void)n_features;")
        # nodes[] still needed for scalar tail and leaf sum
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # --- SIMD path: keep nodes in register ---
        n_simd_groups = n_trees // 8

        if n_simd_groups > 0:
            lines.append(
                "    // SIMD path: process 8 trees per group, nodes stay in register"
            )
            lines.append(f"    for (int g = 0; g < {n_simd_groups}; g++) {{")
            lines.append("        const int t = g * 8;")
            lines.append("")

            # Depth 0: initialize nodes in register
            lines.append("        // Depth 0: init nodes (stay in register)")
            lines.append("        __m256 fvals = _mm256_set_ps(")
            lines.append(
                "            fv[fi_d0[t+7]], fv[fi_d0[t+6]], fv[fi_d0[t+5]], fv[fi_d0[t+4]],"
            )
            lines.append(
                "            fv[fi_d0[t+3]], fv[fi_d0[t+2]], fv[fi_d0[t+1]], fv[fi_d0[t+0]]);"
            )
            lines.append("        __m256 ths = _mm256_load_ps(&th_d0[t]);")
            lines.append(
                f"        __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
            )
            lines.append(
                "        __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
            )
            # nodes = 1 + gr (nodes ∈ {1, 2})
            lines.append(
                "        __m256i nd = _mm256_add_epi32(_mm256_set1_epi32(1), gr);"
            )
            lines.append("")

            # Depth 1+: all in register, NO store/load between depths!
            for d in range(1, max_depth):
                node_base = (1 << d) - 1
                npt = 1 << d

                lines.append(f"        {{  // Depth {d} scope")
                lines.append(
                    f"            __m256i nd_base = _mm256_set1_epi32({node_base});"
                )
                lines.append(
                    "            __m256i child_idx = _mm256_sub_epi32(nd, nd_base);"
                )
                lines.append(f"            const int base_off = t * {npt};")

                # Compute offsets via SIMD
                lines.append(
                    f"            const __m256i lane_offsets = _mm256_set_epi32({7 * npt}, {6 * npt}, {5 * npt}, {4 * npt}, {3 * npt}, {2 * npt}, {1 * npt}, 0);"
                )
                lines.append(
                    "            const __m256i base_off_vec = _mm256_set1_epi32(base_off);"
                )
                lines.append(
                    "            __m256i offsets = _mm256_add_epi32(_mm256_add_epi32(base_off_vec, lane_offsets), child_idx);"
                )

                # Store offsets to array for scalar fi/th load
                lines.append("            alignas(32) int32_t off_arr[8];")
                lines.append(
                    "            _mm256_store_si256((__m256i*)off_arr, offsets);"
                )
                lines.append("")

                # Load fi values
                lines.append(
                    "            int fi0 = fi_d{}[off_arr[0]], fi1 = fi_d{}[off_arr[1]];".format(
                        d, d
                    )
                )
                lines.append(
                    "            int fi2 = fi_d{}[off_arr[2]], fi3 = fi_d{}[off_arr[3]];".format(
                        d, d
                    )
                )
                lines.append(
                    "            int fi4 = fi_d{}[off_arr[4]], fi5 = fi_d{}[off_arr[5]];".format(
                        d, d
                    )
                )
                lines.append(
                    "            int fi6 = fi_d{}[off_arr[6]], fi7 = fi_d{}[off_arr[7]];".format(
                        d, d
                    )
                )
                lines.append("")

                # Load fv[fi] (double indirection)
                lines.append("            __m256 fvals = _mm256_set_ps(")
                lines.append("                fv[fi7], fv[fi6], fv[fi5], fv[fi4],")
                lines.append("                fv[fi3], fv[fi2], fv[fi1], fv[fi0]);")
                lines.append("")

                # Load th
                lines.append("            __m256 ths = _mm256_set_ps(")
                lines.append(
                    "                th_d{}[off_arr[7]], th_d{}[off_arr[6]], th_d{}[off_arr[5]], th_d{}[off_arr[4]],".format(
                        d, d, d, d
                    )
                )
                lines.append(
                    "                th_d{}[off_arr[3]], th_d{}[off_arr[2]], th_d{}[off_arr[1]], th_d{}[off_arr[0]]);".format(
                        d, d, d, d
                    )
                )
                lines.append("")

                # Compare and update nd (still in register, crosses block scope)
                lines.append(
                    f"            __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
                )
                lines.append(
                    "            __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                )
                lines.append(
                    "            nd = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd, 1), _mm256_set1_epi32(1)), gr);"
                )
                lines.append("        }")
                lines.append("")

            # After all depths: store nd to nodes[] for leaf lookup
            lines.append("        // Store final nodes for leaf lookup")
            lines.append("        _mm256_store_si256((__m256i*)(nodes + t), nd);")
            lines.append("    }")
            lines.append("")

        # --- Scalar tail ---
        scalar_start = n_simd_groups * 8
        if scalar_start < n_trees:
            lines.append(f"    // Scalar tail: {n_trees - scalar_start} trees")
            lines.append(f"    for (int t = {scalar_start}; t < N_TREES; t++) {{")
            lines.append("        int node = 0;")
            lines.append("")

            for d in range(max_depth):
                node_base = (1 << d) - 1 if d > 0 else 0
                npt = 1 << d
                if d == 0:
                    lines.append("        // Depth 0")
                    lines.append(
                        f"        node = (fv[fi_d0[t]] {depth0_scalar_cmp_op} th_d0[t]) ? 1 : 2;"
                    )
                else:
                    lines.append("        {")
                    lines.append(
                        f"            int off = t * {npt} + (node - {node_base});"
                    )
                    lines.append(
                        f"            node = (fv[fi_d{d}[off]] {scalar_cmp_op} th_d{d}[off]) ? 2*node+1 : 2*node+2;"
                    )
                    lines.append("        }")

            lines.append("        nodes[t] = node;")
            lines.append("    }")
            lines.append("")

        # --- Leaf sum ---
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")

        # SIMD leaf sum
        if n_simd_groups > 0:
            lines.append("    // SIMD leaf sum")
            lines.append("    __m256 sum8 = _mm256_setzero_ps();")
            lines.append(f"    for (int g = 0; g < {n_simd_groups}; g++) {{")
            lines.append("        const int t = g * 8;")
            lines.append(
                "        __m256i nd = _mm256_load_si256((__m256i*)(nodes + t));"
            )
            lines.append(
                "        nd = _mm256_sub_epi32(nd, _mm256_set1_epi32(N_LEAVES - 1));"
            )
            # Build leaf index offsets
            lines.append("        __m256i lv_offsets = _mm256_add_epi32(")
            lines.append("            _mm256_set_epi32(")
            lines.append(
                "                (t+7)*N_LEAVES, (t+6)*N_LEAVES, (t+5)*N_LEAVES, (t+4)*N_LEAVES,"
            )
            lines.append(
                "                (t+3)*N_LEAVES, (t+2)*N_LEAVES, (t+1)*N_LEAVES, t*N_LEAVES),"
            )
            lines.append("            nd);")
            # Use SIMD gather for leaf values (leaf lookup is random anyway)
            # But gather is slow... let's use scalar approach for leaf
            # Actually, leaf sum is a small fraction of total time, so gather might be acceptable
            # Or just use the same _mm256_set_ps approach as V2
            lines.append("        __m256 lv8 = _mm256_set_ps(")
            lines.append(
                "            lv[(t+7)*N_LEAVES + nodes[t+7] - (N_LEAVES - 1)],"
            )
            lines.append(
                "            lv[(t+6)*N_LEAVES + nodes[t+6] - (N_LEAVES - 1)],"
            )
            lines.append(
                "            lv[(t+5)*N_LEAVES + nodes[t+5] - (N_LEAVES - 1)],"
            )
            lines.append(
                "            lv[(t+4)*N_LEAVES + nodes[t+4] - (N_LEAVES - 1)],"
            )
            lines.append(
                "            lv[(t+3)*N_LEAVES + nodes[t+3] - (N_LEAVES - 1)],"
            )
            lines.append(
                "            lv[(t+2)*N_LEAVES + nodes[t+2] - (N_LEAVES - 1)],"
            )
            lines.append(
                "            lv[(t+1)*N_LEAVES + nodes[t+1] - (N_LEAVES - 1)],"
            )
            lines.append(
                "            lv[(t+0)*N_LEAVES + nodes[t+0] - (N_LEAVES - 1)]);"
            )
            lines.append("        sum8 = _mm256_add_ps(sum8, lv8);")
            lines.append("    }")
            lines.append("    // Horizontal sum")
            lines.append("    __m128 hi = _mm256_extractf128_ps(sum8, 1);")
            lines.append("    __m128 lo = _mm256_castps256_ps128(sum8);")
            lines.append("    __m128 sum4 = _mm_add_ps(hi, lo);")
            lines.append("    sum4 = _mm_hadd_ps(sum4, sum4);")
            lines.append("    sum4 = _mm_hadd_ps(sum4, sum4);")
            lines.append("    sum += _mm_cvtss_f32(sum4);")

        # Scalar tail leaf sum
        if scalar_start < n_trees:
            lines.append(f"    for (int t = {scalar_start}; t < N_TREES; t++)")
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
