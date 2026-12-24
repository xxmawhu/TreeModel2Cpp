"""SoA Coupled Two-Tree Traversal Generator (A5).

Couples tree pairs that share the same fi at the same depth, enabling
shared feature value loads. When two trees have the same fi at a given depth,
only 1 fi lookup and 1 fv load is needed instead of 2.

Key optimization: depth 0 has ~75% coupling rate, saving 1 load per coupled pair.
Deeper levels have lower coupling rates but still contribute.

Layout: same depth-major SoA as soa_nopad, but trees are reordered to put
coupled pairs adjacent. At each depth, coupled pairs check if fi matches
and use a shared fv load when possible.

Generated code structure:
  For each coupled pair (2 trees) at depth d:
    - If fi_d[d][t1] == fi_d[d][t2]:  shared fv load, 2 comparisons
    - Else:                            2 independent fi+fv loads
  For unpaired trees: standard traversal
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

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


def _compute_coupling_matrix(ds_trees: list[DSTreeData], max_depth: int) -> np.ndarray:
    """Compute coupling score for each tree pair.

    Returns coupling_matrix[i][j] = number of depth levels where
    tree i and tree j have the same fi at ALL node offsets at that depth.
    """
    n = len(ds_trees)
    coupling = np.zeros((n, n), dtype=np.int32)

    for i in range(n):
        for j in range(i + 1, n):
            score = 0
            for d in range(max(ds_trees[i].max_depth, ds_trees[j].max_depth)):
                if d >= ds_trees[i].max_depth or d >= ds_trees[j].max_depth:
                    continue
                npt = 1 << d
                all_match = True
                for off in range(npt):
                    fi_i = ds_trees[i].feat_ids[(1 << d) - 1 + off]
                    fi_j = ds_trees[j].feat_ids[(1 << d) - 1 + off]
                    if fi_i != fi_j:
                        all_match = False
                        break
                if all_match:
                    score += 1
            coupling[i][j] = score
            coupling[j][i] = score

    return coupling


def _compute_partial_coupling(ds_trees: list[DSTreeData], max_depth: int) -> np.ndarray:
    """Compute partial coupling: for each pair, count (depth, offset) matches.

    Returns matrix where [i][j] = fraction of shared (depth, offset) nodes
    where fi matches. This captures partial overlap, not just full-depth match.
    """
    n = len(ds_trees)
    coupling = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            matched = 0
            total = 0
            for d in range(max(ds_trees[i].max_depth, ds_trees[j].max_depth)):
                if d >= ds_trees[i].max_depth or d >= ds_trees[j].max_depth:
                    continue
                npt = 1 << d
                for off in range(npt):
                    fi_i = ds_trees[i].feat_ids[(1 << d) - 1 + off]
                    fi_j = ds_trees[j].feat_ids[(1 << d) - 1 + off]
                    total += 1
                    if fi_i == fi_j:
                        matched += 1
            if total > 0:
                coupling[i][j] = matched / total
                coupling[j][i] = coupling[i][j]

    return coupling


def _greedy_pair(ds_trees: list[DSTreeData], max_depth: int) -> list[tuple[int, int]]:
    """Greedy pairing of trees for maximum coupling."""
    n = len(ds_trees)
    if n < 2:
        return []

    coupling = _compute_partial_coupling(ds_trees, max_depth)

    used: set[int] = set()
    pairs: list[tuple[int, int]] = []

    while len(used) < n - 1:
        best_score = -1.0
        best_pair = (-1, -1)

        for i in range(n):
            if i in used:
                continue
            for j in range(i + 1, n):
                if j in used:
                    continue
                if coupling[i][j] > best_score:
                    best_score = coupling[i][j]
                    best_pair = (i, j)

        if best_pair[0] < 0 or best_score <= 0:
            break

        used.add(best_pair[0])
        used.add(best_pair[1])
        pairs.append(best_pair)

    return pairs


class SoaCoupledGenerator(Generator):
    """SoA generator with two-tree coupled traversal (A5).

    Trees are paired by fi similarity. Coupled pairs share fi/fv loads
    when their fi matches at a given depth.
    """

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        group_size: int = 2,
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

        pairs = _greedy_pair(ds_trees, max_depth)
        paired_set = set()
        for t1, t2 in pairs:
            paired_set.add(t1)
            paired_set.add(t2)
        unpaired = [t for t in range(n_trees) if t not in paired_set]

        reorder = []
        for t1, t2 in pairs:
            reorder.append(t1)
            reorder.append(t2)
        reorder.extend(unpaired)
        ds_reordered = [ds_trees[i] for i in reorder]

        n_coupled_pairs = len(pairs)
        n_unpaired = len(unpaired)

        lines = self._generate_header(
            ds_reordered,
            n_trees,
            max_depth,
            n_leaves,
            fi_type,
            n_coupled_pairs,
            n_unpaired,
        )
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str,
        n_coupled_pairs: int,
        n_unpaired: int,
    ) -> list[str]:
        ft = self.float_type
        sfx = "f" if ft == "float" else ""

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
            f"constexpr int N_COUPLED_PAIRS = {n_coupled_pairs};",
            f"constexpr int N_UNPAIRED = {n_unpaired};",
            "",
        ]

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

        # Precompute coupling mask: for each coupled pair at each depth,
        # whether fi[2*p] == fi[2*p+1] at each node offset
        for d in range(max_depth):
            npt = 1 << d
            mask_data = []
            for p in range(n_coupled_pairs):
                t1_ds = ds_trees[2 * p]
                t2_ds = ds_trees[2 * p + 1]
                for off in range(npt):
                    base_node = (1 << d) - 1
                    idx1 = base_node + off
                    idx2 = base_node + off
                    if idx1 < len(t1_ds.feat_ids) and idx2 < len(t2_ds.feat_ids):
                        mask_data.append(
                            1 if t1_ds.feat_ids[idx1] == t2_ds.feat_ids[idx2] else 0
                        )
                    else:
                        mask_data.append(0)

            total_mask = n_coupled_pairs * npt
            lines.append(
                f"alignas(64) static const uint8_t couple_mask_d{d}[{total_mask}] = {{"
            )
            for i in range(0, len(mask_data), 40):
                chunk = ", ".join(str(v) for v in mask_data[i : i + 40])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")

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
        depth0_scalar_cmp_op = "<" if self.use_strict_lt else "<="
        scalar_cmp_op_for_gr = ">=" if self.use_strict_lt else ">"

        lines.append("/**")
        lines.append(" * Single sample prediction (SoA Coupled, depth-major layout).")
        lines.append(" * Coupled tree pairs share feature value loads when fi matches.")
        lines.append(" * Requires -mavx2 compile flag.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # Depth 0 — coupled pairs share fv load
        lines.append("    // Depth 0: coupled pairs + unpaired trees")
        lines.append("    {")
        lines.append("        // Process coupled pairs: shared fi/fv load")
        lines.append("        for (int p = 0; p < N_COUPLED_PAIRS; p++) {")
        lines.append("            int t1 = 2*p;")
        lines.append("            int t2 = 2*p + 1;")
        lines.append(f"            {fi_type} fi_a = fi_d0[t1];")
        lines.append(f"            {fi_type} fi_b = fi_d0[t2];")
        lines.append(f"            {ft} th_a = th_d0[t1];")
        lines.append(f"            {ft} th_b = th_d0[t2];")
        lines.append("")
        lines.append("            if (fi_a == fi_b) {")
        lines.append(f"                {ft} shared_fv = fv[fi_a];")
        lines.append(
            f"                nodes[t1] = (shared_fv {depth0_scalar_cmp_op} th_a) ? 1 : 2;"
        )
        lines.append(
            f"                nodes[t2] = (shared_fv {depth0_scalar_cmp_op} th_b) ? 1 : 2;"
        )
        lines.append("            } else {")
        lines.append(
            f"                nodes[t1] = (fv[fi_a] {depth0_scalar_cmp_op} th_a) ? 1 : 2;"
        )
        lines.append(
            f"                nodes[t2] = (fv[fi_b] {depth0_scalar_cmp_op} th_b) ? 1 : 2;"
        )
        lines.append("            }")
        lines.append("        }")
        lines.append("")
        lines.append("        // Process unpaired trees")
        lines.append("        for (int t = 2*N_COUPLED_PAIRS; t < N_TREES; t++)")
        lines.append(
            f"            nodes[t] = (fv[fi_d0[t]] {depth0_scalar_cmp_op} th_d0[t]) ? 1 : 2;"
        )
        lines.append("    }")
        lines.append("")

        # Depth 1+ — coupled pairs with offset-based coupling check
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(f"    // Depth {d}: coupled pairs + unpaired trees")
            lines.append("    {")
            lines.append("        // Process coupled pairs")
            lines.append("        for (int p = 0; p < N_COUPLED_PAIRS; p++) {")
            lines.append("            int t1 = 2*p;")
            lines.append("            int t2 = 2*p + 1;")
            lines.append(
                f"            int off1 = t1*{npt} + (nodes[t1] - {node_base});"
            )
            lines.append(
                f"            int off2 = t2*{npt} + (nodes[t2] - {node_base});"
            )
            lines.append(f"            {fi_type} fi_a = fi_d{d}[off1];")
            lines.append(f"            {fi_type} fi_b = fi_d{d}[off2];")
            lines.append(f"            {ft} th_a = th_d{d}[off1];")
            lines.append(f"            {ft} th_b = th_d{d}[off2];")
            lines.append("")
            lines.append("            int gr1, gr2;")
            lines.append("            if (fi_a == fi_b) {")
            lines.append(f"                {ft} shared_fv = fv[fi_a];")
            lines.append(
                f"                gr1 = (shared_fv {scalar_cmp_op_for_gr} th_a) ? 1 : 0;"
            )
            lines.append(
                f"                gr2 = (shared_fv {scalar_cmp_op_for_gr} th_b) ? 1 : 0;"
            )
            lines.append("            } else {")
            lines.append(
                f"                gr1 = (fv[fi_a] {scalar_cmp_op_for_gr} th_a) ? 1 : 0;"
            )
            lines.append(
                f"                gr2 = (fv[fi_b] {scalar_cmp_op_for_gr} th_b) ? 1 : 0;"
            )
            lines.append("            }")
            lines.append("            nodes[t1] = 2*nodes[t1] + 1 + gr1;")
            lines.append("            nodes[t2] = 2*nodes[t2] + 1 + gr2;")
            lines.append("        }")
            lines.append("")
            lines.append("        // Process unpaired trees")
            lines.append("        for (int t = 2*N_COUPLED_PAIRS; t < N_TREES; t++) {")
            lines.append(f"            int off = t*{npt} + (nodes[t] - {node_base});")
            lines.append("            int gr;")
            lines.append(
                f"            gr = (fv[fi_d{d}[off]] {scalar_cmp_op_for_gr} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    for (int t = 0; t < N_TREES; t++)")
        lines.append("        sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];")
        lines.append("    return sum;")
        lines.append("}")
        lines.append("")

        lines.append(f"inline {ft} predict(const std::vector<{ft}>& fv) {{")
        lines.append("    return predict(fv.data(), fv.size());")
        lines.append("}")
        lines.append("")

        lines.append("template <size_t N>")
        lines.append(f"inline {ft} predict(const std::array<{ft}, N>& fv) {{")
        lines.append("    return predict(fv.data(), N);")
        lines.append("}")
        lines.append("")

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
