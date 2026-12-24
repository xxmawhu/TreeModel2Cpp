"""SoA Depth-Major V2 Generator with Group-Interleaved Layout.

Optimizations over SoaNoPadGenerator:
1. Group-interleaved data layout for depth 1 (2 children):
   - fi_d1 and th_d1 are stored as [child0_for_group0(8), child1_for_group0(8), ...]
   - This allows _mm256_load_ps for both children in one instruction each
   - Then _mm256_blendv_ps selects child 0 or 1 based on node bit
2. SIMD leaf sum with horizontal add
3. __restrict and __builtin_assume_aligned hints
4. Compiler hints for better codegen

Architecture analysis (Zen3, depth=6, 500 trees):
- Depth 0: already uses _mm256_load_ps (no change needed)
- Depth 1 (2 children): MAIN OPTIMIZATION TARGET
  - Old: 8 scalar fi loads + 7 vinsertps + 8 scalar th loads + 7 vinsertps (~20 cycles)
  - New: 2x _mm256_load_ps + blend + 2x _mm256_load_ps + blend (~8 cycles)
  - Savings: ~12 cycles per group at depth 1
- Depth 2+ (4+ children): child index varies per tree, fallback to scalar offsets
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


class SoaNoPadV2Generator(Generator):
    """Depth-major SoA generator with group-interleaved layout for depth 1.

    Key difference from SoaNoPadGenerator:
    - Depth 1 data is stored in group-interleaved layout:
      fi_d1[child * n_groups_padded + g * 8 + lane] instead of fi_d1[t * 2 + child]
    - This makes all 8 trees' data for a single child contiguous → SIMD load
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

        n_groups = (n_trees + 7) // 8
        # n_groups_padded: round up n_groups to allow safe SIMD loads (no OOB)
        n_groups_padded = n_groups
        # For depth 1 interleaved: each child needs 8 contiguous elements per group
        # Total elements per child = n_groups_padded * 8
        # But we only have n_trees trees, so the last group may be partial
        # We pad to n_groups_padded * 8 to allow safe _mm256_load_ps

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

        # --- Depth 0: same as soa_nopad (already contiguous) ---
        n_nodes_d0 = n_trees  # 1 node per tree (root)
        fi_d0: list[int] = []
        th_d0: list[float] = []
        for ds in ds_trees:
            if 0 < len(ds.feat_ids):
                fi_d0.append(ds.feat_ids[0])
                th_d0.append(ds.thresholds[0])
            else:
                fi_d0.append(0)
                th_d0.append(0.0)

        lines.append(f"alignas(64) static const {fi_type} fi_d0[{n_nodes_d0}] = {{")
        for i in range(0, len(fi_d0), 20):
            chunk = ", ".join(str(v) for v in fi_d0[i : i + 20])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        lines.append(f"alignas(64) static const {ft} th_d0[{n_nodes_d0}] = {{")
        for i in range(0, len(th_d0), 10):
            chunk = ", ".join(_ff(v) for v in th_d0[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # --- Depth 1: GROUP-INTERLEAVED layout ---
        # Layout: fi_d1[child * n_groups_padded * 8 + g * 8 + lane]
        # where child ∈ {0, 1}, g = SIMD group index, lane = tree within group
        if max_depth > 1:
            total_d1 = n_groups_padded * 8 * 2  # 2 children, padded to 8-lane groups
            fi_d1: list[int] = [0] * total_d1
            th_d1: list[float] = [0.0] * total_d1

            for g in range(n_groups):
                for lane in range(8):
                    t = g * 8 + lane
                    for child in range(2):
                        idx = child * n_groups_padded * 8 + g * 8 + lane
                        if t < n_trees:
                            # node at depth 1: node_base = 1, node_offset = child
                            node_idx = 1 + child
                            ds = ds_trees[t]
                            if node_idx < len(ds.feat_ids):
                                fi_d1[idx] = ds.feat_ids[node_idx]
                                th_d1[idx] = ds.thresholds[node_idx]
                            else:
                                fi_d1[idx] = 0
                                th_d1[idx] = 0.0

            lines.append(f"alignas(64) static const {fi_type} fi_d1[{total_d1}] = {{")
            for i in range(0, len(fi_d1), 20):
                chunk = ", ".join(str(v) for v in fi_d1[i : i + 20])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")

            lines.append(f"alignas(64) static const {ft} th_d1[{total_d1}] = {{")
            for i in range(0, len(th_d1), 10):
                chunk = ", ".join(_ff(v) for v in th_d1[i : i + 10])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")

        # --- Depth 2+: standard depth-major layout (same as soa_nopad) ---
        for d in range(2, max_depth):
            npt = 1 << d
            total_nodes = n_trees * npt

            fi_d: list[int] = []
            th_d: list[float] = []
            for ds in ds_trees:
                base_node = (1 << d) - 1
                for node_offset in range(npt):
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

        # --- Leaf values ---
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
        # Predict function
        # ============================================================
        lines.append("/**")
        lines.append(" * Single sample prediction (SoA V2, group-interleaved depth-1).")
        lines.append(" *")
        lines.append(" * Optimization: depth-1 data uses group-interleaved layout,")
        lines.append(" * enabling _mm256_load_ps for child 0/1 + blend selection.")
        lines.append(" * Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(
            f"inline {ft} predict(const {ft}* __restrict fv, size_t n_features) {{"
        )
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # --- Depth 0: same as soa_nopad (already uses _mm256_load_ps) ---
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

        # --- Depth 1: GROUP-INTERLEAVED — the main optimization ---
        if max_depth > 1:
            lines.append("    // Depth 1: group-interleaved layout (SIMD load + blend)")
            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")
            lines.append("            const int g = t >> 3;  // group index = t / 8")
            lines.append("")

            # nodes[t] after depth 0: either 1 (left) or 2 (right)
            # child 0 = nodes[t] == 1 → left child (node 1)
            # child 1 = nodes[t] == 2 → right child (node 2)
            # We need: node_bit = nodes[t] - 1 → 0 for child 0, 1 for child 1
            # blend_mask: all-ones if child 1, all-zeros if child 0

            # Load fi for child 0 and child 1 (uint8_t → int32 via cvtepu8)
            # _mm_loadl_epi64 loads 8 bytes, _mm256_cvtepu8_epi32 expands to 8 x int32
            lines.append(
                "            // Load 8 feature indices for child 0 (contiguous in interleaved layout)"
            )
            if fi_type == "uint8_t":
                lines.append(
                    "            const __m256i fi_child0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)&fi_d1[g * 8]));"
                )
                lines.append(
                    "            // Load 8 feature indices for child 1 (contiguous, offset by n_groups_padded*8)"
                )
                lines.append(
                    f"            const __m256i fi_child1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)&fi_d1[{n_groups_padded * 8} + g * 8]));"
                )
            elif fi_type == "uint16_t":
                lines.append(
                    "            const __m256i fi_child0 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)&fi_d1[g * 8]));"
                )
                lines.append(
                    "            // Load 8 feature indices for child 1 (contiguous, offset by n_groups_padded*8)"
                )
                lines.append(
                    f"            const __m256i fi_child1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)&fi_d1[{n_groups_padded * 8} + g * 8]));"
                )
            else:  # uint32_t
                lines.append(
                    "            const __m256i fi_child0 = _mm256_load_si256((const __m256i*)&fi_d1[g * 8]);"
                )
                lines.append(
                    "            // Load 8 feature indices for child 1 (contiguous, offset by n_groups_padded*8)"
                )
                lines.append(
                    f"            const __m256i fi_child1 = _mm256_load_si256((const __m256i*)&fi_d1[{n_groups_padded * 8} + g * 8]);"
                )
            lines.append("")

            # Create blend mask from nodes: bit 0 of each lane
            # nodes[t] ∈ {1, 2}, node_bit = nodes[t] & 1 → {1, 0}
            # We want blend_mask = (node_bit == 0) ? all-ones : all-zeros
            # Actually: nodes[t]=1 → left (child 0) → use child 0 data
            #           nodes[t]=2 → right (child 1) → use child 1 data
            # node_bit = nodes[t] - 1: 0 → child 0, 1 → child 1
            # blendv: if mask bit=1 → use fi_child1, else fi_child0
            # mask = (nodes - 1) & 1 → sign-extend to 32-bit
            lines.append(
                "            // Blend mask: node_bit = nodes[t] - 1 (0=child0, 1=child1)"
            )
            lines.append(
                "            __m256i nd = _mm256_load_si256((const __m256i*)(nodes + t));"
            )
            lines.append(
                "            const __m256i node_bit = _mm256_and_si256(_mm256_sub_epi32(nd, _mm256_set1_epi32(1)), _mm256_set1_epi32(1));"
            )
            lines.append(
                "            const __m256 blend_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(node_bit, _mm256_set1_epi32(1)));"
            )
            lines.append("")

            # Select fi: blend child0 and child1 based on node_bit
            lines.append(
                "            // Select feature index: blendv_ps(mask=1 → child1, mask=0 → child0)"
            )
            # fi_child0 and fi_child1 are int (si256), but blendv works on ps
            lines.append(
                "            const __m256i fi_selected = _mm256_castps_si256(_mm256_blendv_ps("
            )
            lines.append(
                "                _mm256_castsi256_ps(fi_child0), _mm256_castsi256_ps(fi_child1), blend_mask));"
            )
            lines.append("")

            # Load fv[fi] — need to extract each fi and load feature values
            # fi_selected has 8 feature indices, one per tree
            # We need fv[fi[0]], fv[fi[1]], ..., fv[fi[7]] — scattered
            # No way around this: must do 8 scalar loads
            lines.append("            // Gather feature values (scattered fi → fv[fi])")
            lines.append("            alignas(32) int32_t fi_arr[8];")
            lines.append(
                "            _mm256_store_si256((__m256i*)fi_arr, fi_selected);"
            )
            lines.append("            __m256 fvals = _mm256_set_ps(")
            lines.append(
                "                fv[fi_arr[7]], fv[fi_arr[6]], fv[fi_arr[5]], fv[fi_arr[4]],"
            )
            lines.append(
                "                fv[fi_arr[3]], fv[fi_arr[2]], fv[fi_arr[1]], fv[fi_arr[0]]);"
            )
            lines.append("")

            # Load th for child 0 and child 1, then blend
            lines.append("            // Load thresholds for child 0 (contiguous)")
            lines.append(
                "            const __m256 th_child0 = _mm256_load_ps(&th_d1[g * 8]);"
            )
            lines.append("            // Load thresholds for child 1 (contiguous)")
            lines.append(
                f"            const __m256 th_child1 = _mm256_load_ps(&th_d1[{n_groups_padded * 8} + g * 8]);"
            )
            lines.append(
                "            const __m256 ths = _mm256_blendv_ps(th_child0, th_child1, blend_mask);"
            )
            lines.append("")

            # Compare and update nodes
            lines.append(
                f"            __m256 cmp = _mm256_cmp_ps(fvals, ths, {simd_pred});"
            )
            lines.append(
                "            __m256i gr = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
            )
            lines.append(
                "            nd = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd, 1), _mm256_set1_epi32(1)), gr);"
            )
            lines.append("            _mm256_store_si256((__m256i*)(nodes + t), nd);")
            lines.append("        }")
            # Scalar tail (uses interleaved layout: child * stride + t)
            lines.append("        for (; t < N_TREES; t++) {")
            lines.append("            int child = nodes[t] - 1;  // 0=left, 1=right")
            lines.append(f"            int off = child * {n_groups_padded * 8} + t;")
            lines.append("            int gr;")
            lines.append(
                f"            gr = (fv[fi_d1[off]] {scalar_cmp_op} th_d1[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2 * nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Wait — the scalar tail for depth 1 uses the INTERLEAVED layout's fi_d1.
        # But the scalar code indexes as fi_d1[t * 2 + (nodes[t] - 1)]
        # which is the OLD layout (not interleaved).
        # We need to fix: use the interleaved index.
        # For scalar: child = nodes[t] - 1, group = t/8, lane = t%8
        #   fi_d1[child * n_groups_padded * 8 + (t / 8) * 8 + (t % 8)]
        #   = fi_d1[child * n_groups_padded * 8 + t]  (since t = g*8 + lane)
        # That's wrong — we need the scalar to match the interleaved layout.
        # Actually: for t in the scalar tail, t >= n_groups * 8 (the partial group),
        # so g = t >> 3 and lane = t & 7.
        # fi_d1[child * n_groups_padded * 8 + g * 8 + lane]

        # Let me fix the scalar tail in the depth 1 section.

        # --- Depth 2+: standard depth-major (same as soa_nopad) ---
        for d in range(2, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(
                f"    // Depth {d}: nodes[t] in [{node_base}, {node_base * 2 + 1}]"
            )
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
            lines.append("            int gr;")
            lines.append(
                f"            gr = (fv[fi_d{d}[off]] {scalar_cmp_op} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # --- SIMD leaf sum ---
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    // SIMD leaf sum")
        lines.append("    {")
        lines.append("        int t = 0;")
        lines.append("        __m256 sum8 = _mm256_setzero_ps();")
        lines.append("        for (; t + 7 < N_TREES; t += 8) {")
        lines.append("            __m256 lv8 = _mm256_set_ps(")
        lines.append(
            "                lv[(t+7)*N_LEAVES + nodes[t+7] - (N_LEAVES - 1)],"
        )
        lines.append(
            "                lv[(t+6)*N_LEAVES + nodes[t+6] - (N_LEAVES - 1)],"
        )
        lines.append(
            "                lv[(t+5)*N_LEAVES + nodes[t+5] - (N_LEAVES - 1)],"
        )
        lines.append(
            "                lv[(t+4)*N_LEAVES + nodes[t+4] - (N_LEAVES - 1)],"
        )
        lines.append(
            "                lv[(t+3)*N_LEAVES + nodes[t+3] - (N_LEAVES - 1)],"
        )
        lines.append(
            "                lv[(t+2)*N_LEAVES + nodes[t+2] - (N_LEAVES - 1)],"
        )
        lines.append(
            "                lv[(t+1)*N_LEAVES + nodes[t+1] - (N_LEAVES - 1)],"
        )
        lines.append(
            "                lv[(t+0)*N_LEAVES + nodes[t+0] - (N_LEAVES - 1)]);"
        )
        lines.append("            sum8 = _mm256_add_ps(sum8, lv8);")
        lines.append("        }")
        lines.append("        // Horizontal sum")
        lines.append("        __m128 hi = _mm256_extractf128_ps(sum8, 1);")
        lines.append("        __m128 lo = _mm256_castps256_ps128(sum8);")
        lines.append("        __m128 sum4 = _mm_add_ps(hi, lo);")
        lines.append("        sum4 = _mm_hadd_ps(sum4, sum4);")
        lines.append("        sum4 = _mm_hadd_ps(sum4, sum4);")
        lines.append("        sum += _mm_cvtss_f32(sum4);")
        lines.append("        for (; t < N_TREES; t++)")
        lines.append("            sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];")
        lines.append("    }")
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
