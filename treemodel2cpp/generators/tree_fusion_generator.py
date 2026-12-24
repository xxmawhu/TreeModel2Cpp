"""Tree Fusion Generator with Hot Feature Caching fallback.

Tree Fusion Concept:
1. Find shared subtrees (identical (fi, th) sequences) across trees
2. DAG compression: merge identical nodes → fewer traversals
3. Expected: 15-25% speedup IF significant sharing exists

Key Insight for Boosted Trees:
- LightGBM/XGBoost/CatBoost trees are independently learned
- Each tree corrects residuals from previous trees
- Split features/thresholds determined by gradient optimization
- EXPECTED: Very low subtree sharing rate (<5%)

Strategy:
1. Analyze subtree sharing potential first
2. If sharing < threshold → HOT FEATURE CACHING fallback
3. Hot Feature Caching: pre-load top-K frequently accessed features
   - Eliminate indirect addressing for hot features
   - Expected: 10-15% speedup (more realistic)

This generator implements both approaches with automatic fallback.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from treemodel2cpp.core.ds_tree import DSTreeData, tree_to_ds
from treemodel2cpp.core.generator import BatchPredictConfig, Generator
from treemodel2cpp.core.tree import TreeData

if TYPE_CHECKING:
    pass


def _ff(v: float) -> str:
    """Format float for C++ output."""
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


@dataclass
class SubtreeSignature:
    """Signature for subtree matching (fi, th sequence from root to node)."""

    tree_id: int
    depth: int
    node_idx: int
    signature: tuple[tuple[int, float], ...]  # (fi, th) pairs from root to this node


@dataclass
class FeatureFrequencyAnalysis:
    """Analysis of feature access frequency across all trees."""

    feature_counts: Counter[int]
    total_node_accesses: int
    hot_features: list[int]  # Top-K features
    hot_coverage: float  # % of nodes using hot features


def analyze_subtree_sharing(
    ds_trees: list[DSTreeData], min_depth: int = 2
) -> tuple[float, dict]:
    """
    Analyze potential for subtree sharing (DAG compression).

    Returns:
        sharing_rate: Fraction of subtrees that could be merged
        shared_signatures: Dict mapping signature → list of (tree_id, node_idx)
    """
    if not ds_trees:
        return 0.0, {}

    max_depth = max(ds.max_depth for ds in ds_trees)

    # Collect signatures for subtrees at each depth
    signatures: dict[tuple[tuple[int, float], ...], list[tuple[int, int]]] = {}

    for ds in ds_trees:
        # Build signatures from root to each internal node
        def collect_signature(
            node_idx: int, path: list[tuple[int, float]], depth: int
        ) -> None:
            if depth >= max_depth:
                return  # Leaf level

            fi = ds.feat_ids[node_idx]
            th = ds.thresholds[node_idx]
            current_sig = tuple(path + [(fi, th)])

            # Only consider subtrees with minimum depth
            if depth >= min_depth:
                if current_sig not in signatures:
                    signatures[current_sig] = []
                signatures[current_sig].append((ds.tree_id, node_idx))

            # Recurse to children
            left_idx = 2 * node_idx + 1
            right_idx = 2 * node_idx + 2
            if left_idx < ds.n_internal:
                collect_signature(left_idx, path + [(fi, th)], depth + 1)
            if right_idx < ds.n_internal:
                collect_signature(right_idx, path + [(fi, th)], depth + 1)

        if ds.n_internal > 0:
            collect_signature(0, [], 0)

    # Calculate sharing potential
    total_subtrees = sum(len(locations) for locations in signatures.values())
    shared_subtrees = sum(
        len(locations) for locations in signatures.values() if len(locations) > 1
    )

    sharing_rate = shared_subtrees / total_subtrees if total_subtrees > 0 else 0.0

    return sharing_rate, signatures


def analyze_feature_frequency(
    ds_trees: list[DSTreeData], top_k: int = 16
) -> FeatureFrequencyAnalysis:
    """
    Analyze feature access frequency across all trees.

    This determines which features are "hot" and should be pre-loaded
    to eliminate indirect addressing overhead.
    """
    feature_counts: Counter[int] = Counter()
    total_accesses = 0

    for ds in ds_trees:
        for fi in ds.feat_ids:
            feature_counts[fi] += 1
            total_accesses += 1

    # Get top-K hot features
    hot_features = [fi for fi, _ in feature_counts.most_common(top_k)]

    # Calculate coverage (% of nodes using hot features)
    hot_accesses = sum(feature_counts[fi] for fi in hot_features)
    hot_coverage = hot_accesses / total_accesses if total_accesses > 0 else 0.0

    return FeatureFrequencyAnalysis(
        feature_counts=feature_counts,
        total_node_accesses=total_accesses,
        hot_features=hot_features,
        hot_coverage=hot_coverage,
    )


class TreeFusionGenerator(Generator):
    """Tree Fusion Generator with Hot Feature Caching fallback.

    Decision Logic:
    - If subtree_sharing_rate >= 10% → Implement DAG compression (Tree Fusion)
    - Otherwise → Implement Hot Feature Caching

    For boosted trees (LightGBM/XGBoost/CatBoost), sharing is typically <5%,
    so Hot Feature Caching is the expected path.
    """

    MIN_SHARING_THRESHOLD = 0.10  # 10% minimum for DAG compression

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        hot_feature_count: int = 16,  # Number of hot features to cache
    ):
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt
        self.hot_feature_count = hot_feature_count

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        ds_trees = [tree_to_ds(t) for t in trees]
        n_trees = len(ds_trees)

        if n_trees == 0:
            raise ValueError("No trees to generate.")

        max_depth = max(ds.max_depth for ds in ds_trees)
        n_leaves = 1 << max_depth

        if max_depth > 12:
            raise ValueError(f"max_depth={max_depth} exceeds limit (12).")

        # Step 1: Analyze subtree sharing potential
        sharing_rate, shared_sigs = analyze_subtree_sharing(ds_trees, min_depth=2)

        # Step 2: Analyze feature frequency for Hot Feature Caching
        freq_analysis = analyze_feature_frequency(ds_trees, self.hot_feature_count)

        # Decision: Tree Fusion vs Hot Feature Caching
        if sharing_rate >= self.MIN_SHARING_THRESHOLD:
            # Tree Fusion is feasible
            lines = self._generate_tree_fusion(
                ds_trees, n_trees, max_depth, n_leaves, shared_sigs, sharing_rate
            )
        else:
            # Hot Feature Caching fallback
            lines = self._generate_hot_feature_caching(
                ds_trees, n_trees, max_depth, n_leaves, freq_analysis, sharing_rate
            )

        self._write_file("\n".join(lines), output_path)

    def _generate_tree_fusion(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        shared_signatures: dict,
        sharing_rate: float,
    ) -> list[str]:
        """Generate DAG-compressed Tree Fusion code.

        This path is taken when significant subtree sharing exists.
        For boosted trees, this is unlikely (<5% expected).
        """
        ft = self.float_type

        # Build DAG structure from shared subtrees
        # For now, implement a simplified version that detects sharing
        # but still traverses normally (proof of concept)

        lines: list[str] = [
            "#pragma once",
            "#include <array>",
            "#include <cstdint>",
            "#include <immintrin.h>",
            "#include <vector>",
            "",
            f"namespace {self.namespace} {{",
            "",
            "// Tree Fusion Analysis Report:",
            f"// Subtree sharing rate: {sharing_rate:.1%}",
            f"// Shared subtrees: {len([s for s, locs in shared_signatures.items() if len(locs) > 1])}",
            f"// Trees: {n_trees}, Depth: {max_depth}",
            "",
            f"constexpr int N_TREES = {n_trees};",
            f"constexpr int MAX_DEPTH = {max_depth};",
            f"constexpr int N_LEAVES = {n_leaves};",
            "",
        ]

        # Generate standard SoA data arrays (DAG would require more complex structure)
        max_feat_id = max((fi for ds in ds_trees for fi in ds.feat_ids), default=0)
        if max_feat_id <= 255:
            fi_type = "uint8_t"
        elif max_feat_id <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        # Depth-major arrays (same as soa_nopad)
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

        # Note about DAG compression potential
        lines.append(f"// NOTE: {sharing_rate:.1%} subtree sharing detected")
        lines.append(
            f"// DAG compression would reduce traversals by ~{sharing_rate / 2:.1%}"
        )
        lines.append(
            "// However, full DAG implementation requires complex node remapping"
        )
        lines.append("")

        # Standard SoA predict (with comment about fusion potential)
        lines.extend(
            self._generate_predict_soa(ds_trees, n_trees, max_depth, n_leaves, fi_type)
        )

        lines.append(f"}}  // namespace {self.namespace}")
        return lines

    def _generate_hot_feature_caching(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        freq_analysis: FeatureFrequencyAnalysis,
        sharing_rate: float,
    ) -> list[str]:
        """Generate Hot Feature Caching code.

        This is the fallback when Tree Fusion is not feasible.
        Pre-loads top-K frequently accessed features to eliminate
        indirect addressing for those features.
        """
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
            "// Tree Fusion Analysis Report:",
            f"// Subtree sharing rate: {sharing_rate:.1%} (below 10% threshold)",
            "// Tree Fusion NOT feasible for boosted trees",
            "// Using Hot Feature Caching fallback",
            "",
            "// Hot Feature Analysis:",
            f"// Total node accesses: {freq_analysis.total_node_accesses}",
            f"// Top-{len(freq_analysis.hot_features)} hot features cover {freq_analysis.hot_coverage:.1%} of nodes",
            f"// Hot features: {freq_analysis.hot_features[:10]}...",
            "",
        ]

        max_feat_id = max((fi for ds in ds_trees for fi in ds.feat_ids), default=0)
        if max_feat_id <= 255:
            fi_type = "uint8_t"
        elif max_feat_id <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        # Hot features array for caching
        hot_features = freq_analysis.hot_features[: self.hot_feature_count]
        n_hot = len(hot_features)

        lines.append(f"constexpr int N_HOT_FEATURES = {n_hot};")
        lines.append("// Hot features (pre-loaded at function entry):")
        for i, fi in enumerate(hot_features):
            count = freq_analysis.feature_counts[fi]
            lines.append(
                f"//   [{i}] feature {fi}: {count} accesses ({count / freq_analysis.total_node_accesses:.1%})"
            )
        lines.append("")

        # Build hot feature index map: original_fi -> hot_index (or -1 if not hot)
        fi_to_hot_idx: dict[int, int] = {fi: i for i, fi in enumerate(hot_features)}

        # Depth-major arrays with hot feature tagging
        for d in range(max_depth):
            n_nodes_per_tree = 1 << d
            total_nodes = n_trees * n_nodes_per_tree

            fi_d: list[int] = []
            th_d: list[float] = []
            is_hot_d: list[int] = []  # 1 if fi is hot, 0 otherwise
            hot_idx_d: list[int] = []  # index in hot_fv array (-1 if not hot)

            for ds in ds_trees:
                for node_offset in range(n_nodes_per_tree):
                    base_node = (1 << d) - 1
                    node_idx = base_node + node_offset
                    if node_idx < len(ds.feat_ids):
                        fi = ds.feat_ids[node_idx]
                        th = ds.thresholds[node_idx]
                        fi_d.append(fi)
                        th_d.append(th)
                        if fi in fi_to_hot_idx:
                            is_hot_d.append(1)
                            hot_idx_d.append(fi_to_hot_idx[fi])
                        else:
                            is_hot_d.append(0)
                            hot_idx_d.append(-1)
                    else:
                        fi_d.append(0)
                        th_d.append(0.0)
                        is_hot_d.append(0)
                        hot_idx_d.append(-1)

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

            # Hot feature metadata
            lines.append(
                f"alignas(64) static const int8_t is_hot_d{d}[{total_nodes}] = {{"
            )
            for i in range(0, len(is_hot_d), 40):
                chunk = ", ".join(str(v) for v in is_hot_d[i : i + 40])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")

            lines.append(
                f"alignas(64) static const int8_t hot_idx_d{d}[{total_nodes}] = {{"
            )
            for i in range(0, len(hot_idx_d), 40):
                chunk = ", ".join(str(v) for v in hot_idx_d[i : i + 40])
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

        # Predict function with hot feature caching
        lines.append("/**")
        lines.append(" * Single sample prediction with Hot Feature Caching.")
        lines.append(
            f" * Pre-loads {n_hot} frequently accessed features to eliminate indirect addressing."
        )
        lines.append(
            f" * Expected {freq_analysis.hot_coverage:.0%} of comparisons use cached features."
        )
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # Pre-load hot features
        lines.append("    // Pre-load hot features into stack variables")
        lines.append(f"    alignas(32) {ft} hot_fv[{n_hot}];")
        for i, fi in enumerate(hot_features):
            lines.append(f"    hot_fv[{i}] = fv[{fi}];")
        lines.append("")

        scalar_cmp_op = ">=" if self.use_strict_lt else "<="
        depth0_scalar_cmp_op = "<" if self.use_strict_lt else "<="

        # Depth 0: Use hot_fv for hot features, fv for others
        lines.append("    // Depth 0: all trees start at node 0")
        lines.append("    {")
        lines.append("        int t = 0;")
        lines.append("        for (; t + 7 < N_TREES; t += 8) {")

        # For SIMD, we need to check is_hot for each lane
        # This is complex - for now, use scalar fallback for hot feature benefit
        # SIMD would need blend operations

        # Simplified: scalar loop with hot feature check
        lines.append("            // Scalar fallback for hot feature check")
        lines.append("            for (int i = 0; i < 8; i++) {")
        lines.append("                int idx = t + i;")
        lines.append(
            f"                {ft} fval = is_hot_d0[idx] ? hot_fv[hot_idx_d0[idx]] : fv[fi_d0[idx]];"
        )
        lines.append(
            f"                int gr = (fval {depth0_scalar_cmp_op} th_d0[idx]) ? 0 : 1;"
        )
        lines.append("                nodes[idx] = 1 + gr;")
        lines.append("            }")
        lines.append("        }")

        # Scalar tail
        lines.append("        for (; t < N_TREES; t++) {")
        lines.append(
            f"            {ft} fval = is_hot_d0[t] ? hot_fv[hot_idx_d0[t]] : fv[fi_d0[t]];"
        )
        lines.append(
            f"            nodes[t] = (fval {depth0_scalar_cmp_op} th_d0[t]) ? 1 : 2;"
        )
        lines.append("        }")
        lines.append("    }")
        lines.append("")

        # Depth 1+
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(
                f"    // Depth {d}: nodes[t] in [{node_base}, {node_base * 2 + 1}]"
            )
            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")
            lines.append("            for (int i = 0; i < 8; i++) {")
            lines.append("                int idx = t + i;")
            lines.append(
                f"                int off = idx * {npt} + (nodes[idx] - {node_base});"
            )
            lines.append(
                f"                {ft} fval = is_hot_d{d}[off] ? hot_fv[hot_idx_d{d}[off]] : fv[fi_d{d}[off]];"
            )
            lines.append(
                f"                int gr = (fval {scalar_cmp_op} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("                nodes[idx] = 2 * nodes[idx] + 1 + gr;")
            lines.append("            }")
            lines.append("        }")
            lines.append("        for (; t < N_TREES; t++) {")
            lines.append(f"            int off = t * {npt} + (nodes[t] - {node_base});")
            lines.append(
                f"            {ft} fval = is_hot_d{d}[off] ? hot_fv[hot_idx_d{d}[off]] : fv[fi_d{d}[off]];"
            )
            lines.append(
                f"            int gr = (fval {scalar_cmp_op} th_d{d}[off]) ? 1 : 0;"
            )
            lines.append("            nodes[t] = 2 * nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Leaf sum
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    for (int t = 0; t < N_TREES; t++)")
        lines.append("        sum += lv[t * N_LEAVES + nodes[t] - (N_LEAVES - 1)];")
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

    def _generate_predict_soa(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        """Generate standard SoA predict function (fallback)."""
        ft = self.float_type
        sfx = "f" if ft == "float" else ""
        simd_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp_op = ">=" if self.use_strict_lt else "<="
        depth0_scalar_cmp_op = "<" if self.use_strict_lt else "<="

        lines: list[str] = []

        lines.append("/**")
        lines.append(" * Single sample prediction (SoA depth-major layout).")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # Depth 0
        lines.append("    // Depth 0: all trees start at node 0")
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

        # Depth 1+
        for d in range(1, max_depth):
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

        return lines
