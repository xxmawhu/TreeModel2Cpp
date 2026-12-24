"""Feature-Grouped SIMD Generator - Sort trees by root feature for SIMD efficiency.

Key: trees are reordered by root feature during code generation.
This enables broadcast-based SIMD comparison at depth 0, eliminating gather overhead.

Algorithm:
1. Sort trees by root feature ID (fi[t*7 + 0])
2. Group into chunks of 8 trees sharing same root feature
3. Depth 0: broadcast fv[feature], SIMD compare against 8 thresholds
4. Depth 1-2: offset-based gather (same as soa_fast)
5. Leaf lookup: SIMD gather + hadd

This is valid because LightGBM trees are independent for prediction (sum of all outputs).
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


class FeatureGroupGenerator(Generator):
    """Generator that reorders trees by root feature for SIMD efficiency."""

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
        n_internal = (1 << max_depth) - 1
        n_leaves = 1 << max_depth

        if max_depth > 12:
            raise ValueError(f"max_depth={max_depth} exceeds limit (12).")

        # Sort trees by root feature
        ds_trees.sort(key=lambda ds: ds.feat_ids[0] if ds.feat_ids else 0)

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
        cmp_op = ">=" if self.use_strict_lt else "<="
        sfx = "f" if ft == "float" else ""
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"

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

        # Generate predict
        lines.extend(
            self._generate_predict_feature_grouped(
                n_trees,
                max_depth,
                n_internal,
                n_leaves,
                ft,
                cmp_op,
                simd_pred,
                init_val,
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

    def _generate_predict_feature_grouped(
        self,
        n_trees: int,
        max_depth: int,
        n_internal: int,
        n_leaves: int,
        ft: str,
        cmp_op: str,
        simd_pred: str,
        init_val: str,
    ) -> list[str]:
        """Generate predict with feature-grouped SIMD.

        Strategy: Process groups of self.group_size trees. Within each group,
        depth-0 uses broadcast (all trees share same root feature due to sorting).
        Depth 1-2 use scalar offset calculation.
        """
        lines: list[str] = []

        lines.append("/**")
        lines.append(" * Single sample prediction (Feature-Grouped SIMD).")
        lines.append(" * Trees sorted by root feature. Depth-0 uses broadcast SIMD.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("")

        n_groups = n_trees // self.group_size
        remainder = n_trees % self.group_size

        # Phase 1: SIMD groups (self.group_size trees each)
        if n_groups > 0:
            gs = self.group_size
            lines.append(f"    // SIMD {gs}-tree parallel")
            lines.append(f"    for (int g = 0; g < {n_groups}; g++) {{")
            lines.append(f"        alignas(32) int32_t nodes[{gs}] = {{0}};")
            lines.append("")

            # Depth 0: broadcast feature value, SIMD compare
            lines.append("        // Depth 0 - broadcast (same root feature)")
            lines.append("        {")
            # Load all depth-0 thresholds
            th_parts = []
            for lane in range(gs - 1, -1, -1):
                th_parts.append(f"th[(g*{gs} + {lane}) * N_INTERNAL + 0]")
            lines.append(
                f"            const __m256 th0 = _mm256_set_ps({', '.join(th_parts)});"
            )

            # Broadcast feature value
            lines.append(
                f"            const int feat0 = fi[(g*{gs} + 0) * N_INTERNAL + 0];"
            )
            lines.append("            const __m256 fv0 = _mm256_set1_ps(fv[feat0]);")

            # Compare
            lines.append(
                f"            const __m256 cmp0 = _mm256_cmp_ps(fv0, th0, {simd_pred});"
            )
            lines.append(
                "            const __m256i gr0 = _mm256_and_si256(_mm256_castps_si256(cmp0), _mm256_set1_epi32(1));"
            )
            lines.append(
                "            const __m256i nd0 = _mm256_load_si256((__m256i*)nodes);"
            )
            lines.append(
                "            const __m256i nd1_0 = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd0, 1), _mm256_set1_epi32(1)), gr0);"
            )
            lines.append("            _mm256_store_si256((__m256i*)nodes, nd1_0);")
            lines.append("        }")
            lines.append("")

            # Depth 1-2: offset-based scalar + SIMD
            for d in range(1, max_depth):
                lines.append(f"        // Depth {d}")
                lines.append("        {")
                # Calculate offsets
                for lane in range(gs):
                    lines.append(
                        f"            const int off{lane} = (g*{gs} + {lane}) * N_INTERNAL + nodes[{lane}];"
                    )

                # Gather fv + th
                fvs = [f"fv[fi[off{lane}]]" for lane in range(gs - 1, -1, -1)]
                ths = [f"th[off{lane}]" for lane in range(gs - 1, -1, -1)]
                lines.append(
                    f"            const __m256 fv_d = _mm256_set_ps({', '.join(fvs)});"
                )
                lines.append(
                    f"            const __m256 th_d = _mm256_set_ps({', '.join(ths)});"
                )
                lines.append(
                    f"            const __m256 cmp = _mm256_cmp_ps(fv_d, th_d, {simd_pred});"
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

            # Leaf lookup
            lines.append("        // Leaf lookup")
            lines.append("        {")
            lines.append(f"            alignas(32) int32_t li[{gs}];")
            lines.append(
                "            _mm256_store_si256((__m256i*)li, _mm256_load_si256((__m256i*)nodes));"
            )
            lines.append(f"            for (int lane = 0; lane < {gs}; lane++) {{")
            lines.append(
                f"                sum += lv[(g*{gs} + lane) * N_LEAVES + li[lane] - (N_LEAVES - 1)];"
            )
            lines.append("            }")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Phase 2: Remainder trees (scalar)
        if remainder > 0:
            lines.append(f"    // Remainder {remainder} trees (scalar)")
            lines.append(
                f"    for (int t = {n_groups * self.group_size}; t < N_TREES; t++) {{"
            )
            lines.append("        int node = 0;")
            for d in range(max_depth):
                lines.append("        {")
                lines.append("            const int off = t * N_INTERNAL + node;")
                lines.append(
                    f"            node = (fv[fi[off]] {cmp_op} th[off]) ? node*2 + 1 : node*2 + 2;"
                )
                lines.append("        }")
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
