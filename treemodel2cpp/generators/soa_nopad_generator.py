"""SoA Depth-Major No-Padding Generator for depth=3.

Key changes vs original SoaGenerator:
1. Removes f0_branch padding detection (unnecessary for uniform-depth trees)
2. Keeps depth-major layout (better cache locality per depth)
3. Scalar offset calc (same pattern as soa_fast, but depth-major formula)

The depth-major layout groups data by depth level:
- fi_d0[n_trees] — 1 entry per tree (root features)
- fi_d1[n_trees*2] — 2 entries per tree (depth-1 split nodes)
- fi_d2[n_trees*4] — 4 entries per tree (depth-2 split nodes)
- lv[n_trees * n_leaves] — leaves

At each depth, 8 consecutive trees access a contiguous region of fi_d[d],
which is cache-friendly (1 cache line for depth 0, 2 for depth 1, etc.).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from treemodel2cpp.core.ds_tree import DSTreeData, tree_to_ds
from treemodel2cpp.core.generator import BatchPredictConfig, Generator
from treemodel2cpp.core.tree import TreeData, _fmt_float, _fmt_threshold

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


class SoaNoPadGenerator(Generator):
    """Depth-major SoA generator without padding detection."""

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        accum_double: bool = False,
    ):
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt
        # Leaf storage stays float_type; only summation uses double.
        self.accum_double = accum_double
        self.predict_type = "double" if accum_double else float_type

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        ds_trees = [tree_to_ds(t) for t in trees]
        n_trees = len(ds_trees)
        max_depth = max(ds.max_depth for ds in ds_trees) if ds_trees else 0
        n_leaves = 1 << max_depth

        if max_depth > 12:
            raise ValueError(f"max_depth={max_depth} exceeds limit (12).")

        if max_depth == 0:
            lines = self._generate_constant_header(ds_trees, n_trees)
            self._write_file("\n".join(lines), output_path)
            return

        max_feat_id = max((fi for ds in ds_trees for fi in ds.feat_ids), default=0)
        if max_feat_id <= 255:
            fi_type = "uint8_t"
        elif max_feat_id <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        lines = self._generate_header(ds_trees, n_trees, max_depth, n_leaves, fi_type)
        self._write_file("\n".join(lines), output_path)

    def _generate_constant_header(
        self, ds_trees: list[DSTreeData], n_trees: int
    ) -> list[str]:
        """Emit a constant predictor for zero-depth (single-leaf) forests."""
        ft = self.float_type
        rt = self.predict_type
        total = float(self.base_score)
        for ds in ds_trees:
            total += float(ds.leaf_values[0]) if ds.leaf_values else 0.0
        suffix = "" if (self.accum_double or ft == "double") else "f"
        total_lit = _fmt_float(total, suffix)
        lines = [
            "#pragma once",
            "#include <array>",
            "#include <cstdint>",
            "#include <vector>",
            "",
            f"namespace {self.namespace} {{",
            "",
            f"constexpr int N_TREES = {n_trees};",
            "constexpr int MAX_DEPTH = 0;",
            "constexpr int N_LEAVES = 1;",
            "",
            "/**",
            " * Single sample prediction (constant single-leaf trees).",
            " * Thread-safe.",
            " */",
            f"inline {rt} predict(const {ft}* fv, size_t n_features) {{",
            "    (void)fv;",
            "    (void)n_features;",
            f"    return static_cast<{rt}>({total_lit});",
            "}",
            "",
            f"inline {rt} predict(const std::vector<{ft}>& fv) {{",
            "    return predict(fv.data(), fv.size());",
            "}",
            "",
            "template <size_t N>",
            f"inline {rt} predict(const std::array<{ft}, N>& fv) {{",
            "    return predict(fv.data(), N);",
            "}",
            "",
        ]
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

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        ft = self.float_type
        rt = self.predict_type
        sfx = "f" if ft == "float" else ""
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        # d>0 标量尾部的 gr 语义是「是否走向右子树」：
        # strict_lt: 右子树条件 fv >= th；default(<=): 右子树条件 fv > th
        scalar_cmp_op = ">=" if self.use_strict_lt else ">"
        # Depth 0 scalar tail must use correct comparison direction to match
        # SIMD _CMP_GE_OS/_CMP_GT_OS semantics:
        #   strict_lt: SIMD _CMP_GE_OS → fv >= th → right; scalar: fv < th → left
        #   default:   SIMD _CMP_GT_OS → fv > th  → right; scalar: fv <= th → left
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
                chunk = ", ".join(
                    _fmt_threshold(v, self.use_strict_lt, ft) for v in th_d[i : i + 10]
                )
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
        lines.append(" * Single sample prediction (SoA NoPad, depth-major layout).")
        lines.append(
            " * No padding detection overhead. Optimized for uniform-depth trees."
        )
        lines.append(" * Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(f"inline {rt} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # Depth 0: simple linear access (no offset calculation needed)
        lines.append("    // Depth 0: all trees start at node 0, nodes[t] = 1 or 2")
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
        lines.append("        }")
        lines.append("        for (; t < N_TREES; t++)")
        lines.append(
            f"            nodes[t] = (fv[fi_d0[t]] {depth0_scalar_cmp_op} th_d0[t]) ? 1 : 2;"
        )
        lines.append("    }")
        lines.append("")

        # Depth 1+ — NO padding detection!
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(
                f"    // Depth {d}: nodes[t] in [{node_base}, {node_base * 2 + 1}]"
            )
            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")

            # Compute 8 offset scalars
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

            # Compare — NO padding blend, just direct compare + update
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
            lines.append("            int gr;")
            lines.append(
                f"            gr = (fv[fi_d{d}[off]] {scalar_cmp_op} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Leaf sum: 8-tree vector gather + addps (float32, accum_double=False).
        # Background: round7 issue 59c8b463 asked whether soa still sums leaves
        # scalar per tree; CatBoost vector leaf accumulation cut p50 from 1.122
        # to 1.002 ns/tree by replacing scalar lane extraction/summation with
        # one gather + addps per 8-tree group and one final horizontal sum.
        # float_type=double and accum_double=True keep the scalar loop so the
        # float32 gather never changes the accumulator precision contract.
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        if self.accum_double:
            init_val = f"static_cast<double>({init_val})"
        lines.append(f"    {rt} sum = {init_val};")
        vector_leaf = ft == "float" and not self.accum_double
        if vector_leaf:
            lane_stride = ", ".join(str(i * n_leaves) for i in range(8))
            lines.append("    __m256 accv = _mm256_setzero_ps();")
            lines.append("    int t = 0;")
            lines.append("    for (; t + 7 < N_TREES; t += 8) {")
            lines.append(
                "        __m256i leaf_idx = _mm256_sub_epi32("
                "_mm256_load_si256((__m256i*)(nodes + t)), "
                f"_mm256_set1_epi32({n_leaves - 1}));"
            )
            lines.append(
                f"        __m256i offs = _mm256_add_epi32(leaf_idx, _mm256_setr_epi32({lane_stride}));"
            )
            lines.append(
                "        __m256 lv_vec = _mm256_i32gather_ps(lv + t * N_LEAVES, offs, 4);"
            )
            lines.append("        accv = _mm256_add_ps(accv, lv_vec);")
            lines.append("    }")
            lines.append("    __m128 lo = _mm256_castps256_ps128(accv);")
            lines.append("    __m128 hi = _mm256_extractf128_ps(accv, 1);")
            lines.append("    __m128 s = _mm_add_ps(lo, hi);")
            lines.append("    s = _mm_hadd_ps(s, s);")
            lines.append("    s = _mm_hadd_ps(s, s);")
            lines.append("    sum += _mm_cvtss_f32(s);")
            lines.append("    for (; t < N_TREES; t++)")
            lines.append("        sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];")
        else:
            lines.append("    for (int t = 0; t < N_TREES; t++)")
            if self.accum_double:
                lines.append(
                    "        sum += static_cast<double>(lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)]);"
                )
            else:
                lines.append(
                    "        sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];"
                )
        lines.append("    return sum;")
        lines.append("}")
        lines.append("")

        # Overloads
        lines.append(f"inline {rt} predict(const std::vector<{ft}>& fv) {{")
        lines.append("    return predict(fv.data(), fv.size());")
        lines.append("}")
        lines.append("")

        lines.append("template <size_t N>")
        lines.append(f"inline {rt} predict(const std::array<{ft}, N>& fv) {{")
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
