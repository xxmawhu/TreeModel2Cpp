"""QuickScorer-inspired branchless bitvector generator.

Key insight: Instead of root-to-leaf tree traversal with dependent loads,
evaluate ALL tree nodes via bitvector accumulation. Each internal node's
comparison result sets a bit in the tree's 64-bit bitvector. After all
features are processed, the bitvector directly encodes the leaf path.

Features ordered by feature index. Per-feature processing is branchless.
Uses pre-grouped (tree_idx, node_idx, threshold) tuples.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from treemodel2cpp.core.ds_tree import tree_to_ds
from treemodel2cpp.core.generator import Generator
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


class QuickScorerGenerator(Generator):
    """Branchless bitvector-based generator (QuickScorer-style)."""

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
        n_internal = n_leaves - 1

        max_feat_id = max((fi for ds in ds_trees for fi in ds.feat_ids), default=0)

        # Build feature-grouped index: feature → list of (tree_idx, node_idx, threshold)
        # node_idx is the heap index within the tree (0..n_internal-1)
        feature_groups: dict[int, list[tuple[int, int, float]]] = {}
        for t, ds in enumerate(ds_trees):
            for node_idx in range(n_internal):
                if node_idx < len(ds.feat_ids) and node_idx < len(ds.thresholds):
                    fi = ds.feat_ids[node_idx]
                    th = ds.thresholds[node_idx]
                    if fi not in feature_groups:
                        feature_groups[fi] = []
                    feature_groups[fi].append((t, node_idx, th))

        # Leaf values
        lv_flat: list[float] = []
        for ds in ds_trees:
            if ds.max_depth < max_depth:
                fanout = 1 << (max_depth - ds.max_depth)
                for lv_val in ds.leaf_values:
                    lv_flat.extend([lv_val] * fanout)
            else:
                lv_flat.extend(ds.leaf_values)

        lines = self._generate(
            n_trees,
            max_depth,
            n_leaves,
            n_internal,
            max_feat_id,
            feature_groups,
            lv_flat,
        )
        self._write_file("\n".join(lines), output_path)

    def _generate(
        self,
        n_trees,
        max_depth,
        n_leaves,
        n_internal,
        max_feat_id,
        feature_groups,
        lv_flat,
    ) -> list[str]:
        ft = self.float_type
        sfx = "f" if ft == "float" else ""

        lines = [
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
            f"constexpr int N_INTERNAL = {n_internal};",
            f"constexpr int N_FEATURES = {max_feat_id + 1};",
            "",
        ]

        # Emit feature-grouped data as three parallel static arrays:
        # For each feature f:
        #   groups_start[f] = start index into flat arrays
        #   groups_count[f] = count of nodes using this feature
        #   flat_tree_ids[], flat_node_ids[], flat_thresholds[]

        total_nodes = sum(len(v) for v in feature_groups.values())

        flat_trees: list[int] = []
        flat_nodes: list[int] = []
        flat_thresholds: list[float] = []
        groups_start: list[int] = []
        groups_count: list[int] = []

        for f in range(max_feat_id + 1):
            groups_start.append(len(flat_trees))
            entries = feature_groups.get(f, [])
            groups_count.append(len(entries))
            for tree_idx, node_idx, th in entries:
                flat_trees.append(tree_idx)
                flat_nodes.append(node_idx)
                flat_thresholds.append(th)

        # groups_start array
        lines.append(f"alignas(64) static const uint32_t gs[{max_feat_id + 1}] = {{")
        for i in range(0, len(groups_start), 15):
            lines.append(f"    {', '.join(str(v) for v in groups_start[i : i + 15])},")
        lines.append("};\n")

        # groups_count array
        lines.append(f"alignas(64) static const uint16_t gc[{max_feat_id + 1}] = {{")
        for i in range(0, len(groups_count), 20):
            lines.append(f"    {', '.join(str(v) for v in groups_count[i : i + 20])},")
        lines.append("};\n")

        # flat tree ids (uint16 for tree index up to 65535)
        lines.append(f"alignas(64) static const uint16_t ft_id[{total_nodes}] = {{")
        for i in range(0, len(flat_trees), 20):
            lines.append(f"    {', '.join(str(v) for v in flat_trees[i : i + 20])},")
        lines.append("};\n")

        # flat node ids (uint8 for node index up to 255)
        lines.append(f"alignas(64) static const uint8_t fn_id[{total_nodes}] = {{")
        for i in range(0, len(flat_nodes), 30):
            lines.append(f"    {', '.join(str(v) for v in flat_nodes[i : i + 30])},")
        lines.append("};\n")

        # flat thresholds
        lines.append(f"alignas(64) static const {ft} fth[{total_nodes}] = {{")
        for i in range(0, len(flat_thresholds), 10):
            lines.append(
                f"    {', '.join(_ff(v) for v in flat_thresholds[i : i + 10])},"
            )
        lines.append("};\n")

        # Leaf values
        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            lines.append(f"    {', '.join(_ff(v) for v in lv_flat[i : i + 10])},")
        lines.append("};\n")

        # Leaf lookup table: bitvector → leaf index
        # For a complete binary tree, each bitvector pattern encodes a path.
        # Precompute mapping for all 2^n_internal possible bitvectors.
        # But that's 2^63 = too big. So compute leaf from bitvector at runtime.

        # Main predict function
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        scalar_cmp = ">=" if self.use_strict_lt else ">"

        lines.append("/**")
        lines.append(" * QuickScorer: Branchless bitvector-based prediction.")
        lines.append(" * Processes ALL nodes feature-at-a-time, branchless inner loop.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append("")

        # Zero bitvectors (one uint64_t per tree)
        lines.append(f"    uint64_t bv[{n_trees}];")
        lines.append("    for (int t = 0; t < N_TREES; t++) bv[t] = 0;")
        lines.append("")

        num_feats = max_feat_id + 1
        lines.append(f"    for (int fi = 0; fi < {num_feats}; fi++) {{")
        lines.append("        uint16_t cnt = gc[fi];")
        lines.append("        if (cnt == 0) continue;")
        lines.append("        float fval = fv[fi];")
        lines.append("        uint32_t start = gs[fi];")
        lines.append("        uint32_t end = start + cnt;")
        lines.append("")
        lines.append("        for (uint32_t i = start; i < end; i++) {")
        lines.append("            uint16_t t = ft_id[i];")
        lines.append("            uint8_t  n = fn_id[i];")
        # Branchless: (fval > threshold) ? (1ULL << n) : 0
        # Use float comparison result cast to uint64_t
        lines.append(
            f"            uint64_t bit = (fval {scalar_cmp} fth[i]) ? (1ULL << n) : 0ULL;"
        )
        lines.append("            bv[t] |= bit;")
        lines.append("        }")
        lines.append("    }")
        lines.append("")

        # Compute leaf index from bitvector for each tree
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    for (int t = 0; t < N_TREES; t++) {")
        lines.append("        uint64_t bits = bv[t];")
        lines.append("        int leaf = 0;")
        lines.append("        for (int d = 0; d < MAX_DEPTH; d++) {")
        lines.append("            int node = (1 << d) - 1 + leaf;")
        lines.append("            leaf = leaf * 2 + ((bits >> node) & 1);")
        lines.append("        }")
        lines.append("        sum += lv[t * N_LEAVES + leaf];")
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
        lines.append(f"}}  // namespace {self.namespace}")
        return lines
