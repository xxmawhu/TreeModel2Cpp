"""
SIMD Forest-Traversal C++ code generator for treemodel2cpp.

Implements the "8-tree parallel forest traversal" algorithm using AVX2 gather
instructions. All trees in the model are merged into a single flat Forest
data structure, and 8 trees are traversed simultaneously in a SIMD loop.

Algorithm per group of 8 (float) or 4 (double) trees:
  1. Initialize curr_nodes = {0, 0, ..., 0} (all trees start at root)
  2. Loop:
     a. Check if all trees reached leaves (active_mask test)
     b. Gather feature_ids and split thresholds from forest arrays
     c. Gather sample feature values using the feature indices
     d. Compare feature values vs thresholds → mask
     e. Gather left/right child indices
     f. Blend: select left or right child based on mask
     g. Protect already-leaf nodes (active_mask blend)
  3. All trees at leaves → gather leaf values → horizontal sum → return

Feature Remapping Optimization (remap_features=True):
  - Analyzes feature usage frequency across all trees
  - Remaps high-frequency features to consecutive IDs (0, 1, 2, ...)
  - Top 8 features → IDs 0-7 → fit in single cache line (64B)
  - Reduces cache misses during feature value gather
  - Requires user to provide remapped feature array via get_feature_remap()

Reference: plan/new_simd.md
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from ..core.generator import BatchPredictConfig, Generator
from ..core.tree import TreeData


def _fmt_float(v: float) -> str:
    """Format a float as a valid C++ literal, avoiding illegal forms like '600039f'."""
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


# ---------------------------------------------------------------------------
# SIMD configuration per float type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimdConfig:
    """Code-generation parameters for a specific float type."""

    lanes: int  # SIMD lane count
    epi32_type: str  # integer SIMD register type
    ps_type: str  # float SIMD register type
    set1_epi32: str  # broadcast int32
    set1_ps: str  # broadcast float
    cmpgt_epi32: str  # signed int32 greater-than
    testz_si256: str  # test-if-all-zero
    i32gather_epi32: str  # gather int32
    i32gather_ps: str  # gather float
    cmp_ps: str  # compare floats
    cmp_pred: str  # comparison predicate
    castps_si256: str  # cast float mask → int mask
    blendv_epi8: str  # variable blend (byte-level)
    hadd_ps: str  # horizontal add
    suffix: str  # float literal suffix ("f" or "")


_FLOAT_CONFIG = SimdConfig(
    lanes=8,
    epi32_type="__m256i",
    ps_type="__m256",
    set1_epi32="_mm256_set1_epi32",
    set1_ps="_mm256_set1_ps",
    cmpgt_epi32="_mm256_cmpgt_epi32",
    testz_si256="_mm256_testz_si256",
    i32gather_epi32="_mm256_i32gather_epi32",
    i32gather_ps="_mm256_i32gather_ps",
    cmp_ps="_mm256_cmp_ps",
    cmp_pred="_CMP_LT_OQ",
    castps_si256="_mm256_castps_si256",
    blendv_epi8="_mm256_blendv_epi8",
    hadd_ps="_mm256_hadd_ps",
    suffix="f",
)

_DOUBLE_CONFIG = SimdConfig(
    lanes=4,
    epi32_type="__m256i",
    ps_type="__m256d",
    set1_epi32="_mm256_set1_epi32",
    set1_ps="_mm256_set1_pd",
    cmpgt_epi32="_mm256_cmpgt_epi32",
    testz_si256="_mm256_testz_si256",
    i32gather_epi32="_mm256_i32gather_epi32",
    i32gather_ps="_mm256_i32gather_pd",
    cmp_ps="_mm256_cmp_pd",
    cmp_pred="_CMP_LT_OQ",
    castps_si256="_mm256_castpd_si256",
    blendv_epi8="_mm256_blendv_epi8",
    hadd_ps="_mm256_hadd_pd",
    suffix="",
)


def _get_config(float_type: str) -> SimdConfig:
    if float_type == "float":
        return _FLOAT_CONFIG
    return _DOUBLE_CONFIG


# ---------------------------------------------------------------------------
# Feature remapping for cache optimization
# ---------------------------------------------------------------------------


def _build_feature_remap(trees: list[TreeData], n_features: int) -> list[int]:
    """Build feature remap table based on usage frequency.

    High-frequency features are remapped to consecutive IDs starting from 0.
    This ensures top features fit in fewer cache lines.

    Args:
        trees: List of TreeData objects
        n_features: Total number of features in the model (including unused ones)

    Returns:
        List where remap[original_feature_id] = remapped_id

    Note:
        All features (including unused ones) get unique remapped IDs to avoid collisions.
    """
    # Count feature usage across all trees
    feature_counter: Counter[int] = Counter()
    for tree in trees:
        n_internal = tree.num_leaves - 1
        for i in range(n_internal):
            feature_counter[tree.split_feature[i]] += 1

    if not feature_counter:
        # No features (empty model)
        return []

    # Sort features by frequency (descending)
    sorted_features = sorted(feature_counter.keys(), key=lambda f: -feature_counter[f])

    # Build remap table: original_id → remapped_id
    # All features must have unique remapped IDs
    remap = list(range(n_features))  # Default: identity mapping (0→0, 1→1, ...)

    # Now reassign: high-frequency features get low IDs
    # Build inverse map: remapped_id → original_id
    # Then assign used features first, starting from 0
    used_set = set(sorted_features)
    next_id = 0

    # Assign used features (sorted by frequency) to consecutive IDs
    for orig_id in sorted_features:
        remap[orig_id] = next_id
        next_id += 1

    # Assign unused features to remaining IDs
    for orig_id in range(n_features):
        if orig_id not in used_set:
            remap[orig_id] = next_id
            next_id += 1

    logger.info(
        f"Feature remap: top 8 features {sorted_features[:8]} → IDs 0-7 "
        f"({sum(feature_counter[f] for f in sorted_features[:8])}/{sum(feature_counter.values())} accesses)"
    )

    return remap


@dataclass(frozen=True)
class ForestArrays:
    """Flat arrays representing a forest of decision trees.

    Internal nodes use indices 0..N-1.
    Leaf nodes use negative indices: leaf idx i stored as -(i+1).
    All arrays are concatenated across trees in the group.
    """

    feature_ids: list[
        int
    ]  # split_feature for all internal nodes (remapped if remap_features)
    split_vals: list[float]  # threshold for all internal nodes
    left_children: list[int]  # left_child for all internal nodes
    right_children: list[int]  # right_child for all internal nodes
    leaf_values: list[float]  # leaf_value for all leaves
    tree_offsets: list[int]  # starting internal-node index for each tree
    max_iters: int  # max depth across the group (loop bound)
    n_internal: int  # total internal nodes across the group


def _build_forest(
    group: list[TreeData], feature_remap: list[int] | None = None
) -> ForestArrays:
    """Build flat forest arrays from a group of trees.

    Internal nodes are concatenated. Leaf pointers (negative values) are
    re-indexed to account for the offset within the combined forest.

    Args:
        group: List of trees in this SIMD group
        feature_remap: Optional remap table [original_id → remapped_id].
                       If provided, feature_ids are remapped.
    """
    feature_ids: list[int] = []
    split_vals: list[float] = []
    left_children: list[int] = []
    right_children: list[int] = []
    leaf_values: list[float] = []
    tree_offsets: list[int] = []

    internal_offset = 0
    leaf_offset = 0
    max_depth = 0

    for tree in group:
        tree_offsets.append(internal_offset)
        n_internal = tree.num_leaves - 1
        max_depth = max(max_depth, n_internal)  # upper bound for iterations

        # Append leaf values
        leaf_values.extend(tree.leaf_value)

        # Append internal node data with re-indexed child pointers
        for i in range(n_internal):
            # Apply feature remap if provided
            orig_fid = tree.split_feature[i]
            if feature_remap and orig_fid < len(feature_remap):
                remapped_fid = feature_remap[orig_fid]
            else:
                remapped_fid = orig_fid
            feature_ids.append(remapped_fid)
            split_vals.append(tree.threshold[i])

            # Re-index left child
            lc = tree.left_child[i]
            if lc >= 0:
                left_children.append(lc + internal_offset)
            else:
                # Leaf: -(leaf_idx+1) → -(leaf_offset + leaf_idx + 1)
                leaf_idx = -lc - 1
                left_children.append(-(leaf_offset + leaf_idx + 1))

            # Re-index right child
            rc = tree.right_child[i]
            if rc >= 0:
                right_children.append(rc + internal_offset)
            else:
                leaf_idx = -rc - 1
                right_children.append(-(leaf_offset + leaf_idx + 1))

        internal_offset += n_internal
        leaf_offset += tree.num_leaves

    return ForestArrays(
        feature_ids=feature_ids,
        split_vals=split_vals,
        left_children=left_children,
        right_children=right_children,
        leaf_values=leaf_values,
        tree_offsets=tree_offsets,
        max_iters=max_depth,
        n_internal=internal_offset,
    )


# ---------------------------------------------------------------------------
# SIMD code generator
# ---------------------------------------------------------------------------


class SimdGenerator(Generator):
    """Generates SIMD-optimized C++ header using forest-traversal algorithm.

    Feature Remapping:
    When remap_features=True, feature IDs are remapped based on usage frequency.
    High-frequency features are assigned consecutive IDs (0, 1, 2, ...).
    This optimizes cache efficiency: top 8 features fit in 1 cache line.

    User must provide remapped feature array:
      1. Call get_feature_remap() to get remap table
      2. Remap input features: fv_remapped[remap[original_fid]] = fv_original[original_fid]
      3. Pass fv_remapped to predict()
    """

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        remap_features: bool = False,
        n_features: int | None = None,
        base_score: float = 0.0,
    ):
        self.namespace = namespace
        self.float_type = float_type
        self.remap_features = remap_features
        self.n_features = n_features
        self.cfg = _get_config(float_type)
        self.feature_remap: list[int] | None = None
        self.base_score = base_score

    @logger.catch
    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        """Generate SIMD C++ header.

        If remap_features=True, also builds feature remap table.
        """
        if self.remap_features:
            if self.n_features is None:
                # Fallback: estimate from tree features (may miss unused features)
                max_fid = 0
                for tree in trees:
                    n_internal = tree.num_leaves - 1
                    for i in range(n_internal):
                        max_fid = max(max_fid, tree.split_feature[i])
                n_features = max_fid + 1
                logger.warning(
                    f"n_features not provided, using estimated value {n_features} "
                    f"(may not include unused features)"
                )
            else:
                n_features = self.n_features
            self.feature_remap = _build_feature_remap(trees, n_features)

        content = self._build_header(trees)
        self._write_file(content, output_path)
        logger.info(f"Generated SIMD C++ header: {output_path}")

    def get_feature_remap(self) -> list[int] | None:
        """Return feature remap table after generation.

        Returns:
            List where remap[original_feature_id] = remapped_feature_id
            None if remap_features=False or not yet generated
        """
        return self.feature_remap

    # -----------------------------------------------------------------------
    # Header assembly
    # -----------------------------------------------------------------------

    def _build_header(self, trees: list[TreeData]) -> str:
        lines: list[str] = []
        cfg = self.cfg

        lines.append("#pragma once")
        lines.append("#include <array>")
        lines.append("#include <cstddef>")
        lines.append("#include <cstdint>")
        lines.append("#include <vector>")
        lines.append("#include <immintrin.h>")
        lines.append("")

        if self.namespace:
            lines.append(f"namespace {self.namespace} {{")
            lines.append("")

        # Generate feature remap table (if enabled)
        if self.remap_features and self.feature_remap:
            n_features = len(self.feature_remap)
            remap_vals = ", ".join(str(r) for r in self.feature_remap)
            lines.append("// Feature remap table: original_id → remapped_id")
            lines.append("// Top features mapped to IDs 0-7 (fit in 1 cache line)")
            lines.append(
                f"static const int FEATURE_REMAP[{n_features}] = {{{remap_vals}}};"
            )
            lines.append("")
            lines.append("/**")
            lines.append(" * Remap feature array for cache-optimized SIMD access.")
            lines.append(" * @param src Original feature array [n_features]")
            lines.append(" * @param dst Remapped feature array [n_features] (output)")
            lines.append(" * @param n_features Number of features")
            lines.append(" */")
            lines.append(
                "inline void remap_features(const float* src, float* dst, size_t n_features) {"
            )
            lines.append("    for (size_t i = 0; i < n_features; i++) {")
            lines.append("        dst[FEATURE_REMAP[i]] = src[i];")
            lines.append("    }")
            lines.append("}")
            lines.append("")

        # Group trees
        gs = cfg.lanes
        groups = [trees[i : i + gs] for i in range(0, len(trees), gs)]
        full_groups = [g for g in groups if len(g) == gs]
        remainder_groups = [g for g in groups if len(g) < gs]

        # Generate forest struct + traversal functions for full groups
        for group_idx, group in enumerate(full_groups):
            forest = _build_forest(group, self.feature_remap)
            lines.append(self._generate_forest_traversal(group_idx, group, forest))
            lines.append("")

        # Scalar fallback for remainder (non-full groups)
        for group_idx, group in enumerate(remainder_groups):
            for tree in group:
                lines.append(self._generate_scalar_tree(tree))
                lines.append("")

        # predict()
        lines.append(self._generate_predict(trees, full_groups, remainder_groups))
        lines.append("")

        # predict_batch()
        lines.append(self._generate_batch())
        lines.append("")

        if self.namespace:
            lines.append(f"}}  // namespace {self.namespace}")
            lines.append("")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Forest traversal function (core SIMD algorithm)
    # -----------------------------------------------------------------------

    def _generate_forest_traversal(
        self,
        group_idx: int,
        group: list[TreeData],
        forest: ForestArrays,
    ) -> str:
        """Generate SIMD forest-traversal function for a full group."""
        ft = self.float_type
        cfg = self.cfg

        lines: list[str] = []

        # Comment header
        tree_ids = [t.tree_id for t in group]
        lines.append(f"// SIMD group {group_idx}: trees {tree_ids[0]}-{tree_ids[-1]}")
        lines.append(
            f"// Forest: {forest.n_internal} internal nodes, "
            f"{len(forest.leaf_values)} leaves, max_iters={forest.max_iters}"
        )

        # Function signature
        lines.append('__attribute__((optimize("O3")))')
        lines.append(f"inline {ft} predict_by_group_{group_idx}(const {ft}* fv) {{")
        lines.append("    (void)fv;")

        # --- Forest data arrays ---
        n_int = forest.n_internal
        n_leaf = len(forest.leaf_values)

        # feature_ids array (int32)
        feat_arr = ", ".join(str(f) for f in forest.feature_ids)
        lines.append(f"    static const int32_t feature_ids[{n_int}] = {{{feat_arr}}};")

        # split_vals array (float)
        sv_arr = ", ".join(_fmt_float(v) for v in forest.split_vals)
        lines.append(f"    static const {ft} split_vals[{n_int}] = {{{sv_arr}}};")

        # left_children array (int32)
        lc_arr = ", ".join(str(c) for c in forest.left_children)
        lines.append(f"    static const int32_t left_children[{n_int}] = {{{lc_arr}}};")

        # right_children array (int32)
        rc_arr = ", ".join(str(c) for c in forest.right_children)
        lines.append(
            f"    static const int32_t right_children[{n_int}] = {{{rc_arr}}};"
        )

        # leaf_values array (float)
        lv_arr = ", ".join(_fmt_float(v) for v in forest.leaf_values)
        lines.append(f"    static const {ft} leaf_values[{n_leaf}] = {{{lv_arr}}};")

        # tree_start_nodes (initial node offsets for each tree)
        # Always use 8 int32 entries for _mm256_set_epi32, pad with 0 for unused lanes
        starts_list = list(forest.tree_offsets) + [0] * (8 - len(forest.tree_offsets))
        starts = ", ".join(str(s) for s in starts_list)
        lines.append(f"    static const int32_t tree_starts[8] = {{{starts}}};")

        lines.append("")

        # --- SIMD traversal loop ---
        # Initialize curr_nodes with tree_starts (always __m256i with 8 lanes)
        starts_args = ", ".join(f"tree_starts[{i}]" for i in range(7, -1, -1))
        lines.append(f"    __m256i curr_nodes = _mm256_set_epi32({starts_args});")
        lines.append(f"    {cfg.epi32_type} zero_reg = {cfg.set1_epi32}(0);")
        lines.append(f"    {cfg.epi32_type} neg_one = {cfg.set1_epi32}(-1);")
        lines.append(f"    const {ft}* sample_features = fv;")
        lines.append("")

        # max_iters as loop bound (conservative upper bound)
        max_iters = forest.max_iters
        lines.append(f"    for (int iter = 0; iter < {max_iters}; iter++) {{")

        # Step 1: active_mask — which trees are still at internal nodes
        # Internal nodes have indices >= 0, leaves have negative indices
        # active_mask = (curr_nodes >= 0) = (curr_nodes > -1)
        lines.append(
            f"        {cfg.epi32_type} active_mask = "
            f"{cfg.cmpgt_epi32}(curr_nodes, neg_one);"
        )
        lines.append(f"        if ({cfg.testz_si256}(active_mask, active_mask)) {{")
        lines.append("            break;")
        lines.append("        }")
        lines.append("")

        # Step 1.5: Mask out negative indices to prevent invalid gather.
        # Replace negative (leaf) node indices with 0 (safe dummy index).
        # active_mask has 0xFFFFFFFF for active (internal) nodes, 0 for leaves.
        # AND with active_mask keeps internal indices, zeros out leaf indices.
        # Then OR with a safe node (node 0) for inactive lanes.
        # Actually simpler: blend curr_nodes with zero_reg using NOT active_mask.
        lines.append(
            f"        {cfg.epi32_type} safe_nodes = "
            f"{cfg.blendv_epi8}(zero_reg, curr_nodes, active_mask);"
        )
        lines.append("")

        # Step 2: Gather feature indices and split thresholds (using safe_nodes)
        lines.append(
            f"        {cfg.epi32_type} f_idx = "
            f"{cfg.i32gather_epi32}(feature_ids, safe_nodes, 4);"
        )
        lines.append(
            f"        {cfg.ps_type} splits = "
            f"{cfg.i32gather_ps}(split_vals, safe_nodes, 4);"
        )
        lines.append("")

        # Step 3: Gather sample feature values (double gather)
        lines.append(
            f"        {cfg.ps_type} f_vals = "
            f"{cfg.i32gather_ps}(sample_features, f_idx, 4);"
        )
        lines.append("")

        # Step 4: Compare feature values vs thresholds
        lines.append(
            f"        {cfg.ps_type} cmp_mask_ps = "
            f"{cfg.cmp_ps}(f_vals, splits, {cfg.cmp_pred});"
        )
        lines.append(
            f"        {cfg.epi32_type} cmp_mask = {cfg.castps_si256}(cmp_mask_ps);"
        )
        lines.append("")

        # Step 5: Gather left and right children (using safe_nodes)
        lines.append(
            f"        {cfg.epi32_type} left_ch = "
            f"{cfg.i32gather_epi32}(left_children, safe_nodes, 4);"
        )
        lines.append(
            f"        {cfg.epi32_type} right_ch = "
            f"{cfg.i32gather_epi32}(right_children, safe_nodes, 4);"
        )
        lines.append("")

        # Step 6: Blend — select left or right based on comparison
        lines.append(
            f"        {cfg.epi32_type} next_nodes = "
            f"{cfg.blendv_epi8}(right_ch, left_ch, cmp_mask);"
        )
        lines.append("")

        # Step 7: Leaf protection — preserve already-leaf nodes
        lines.append(
            f"        curr_nodes = {cfg.blendv_epi8}(curr_nodes, next_nodes, active_mask);"
        )
        lines.append("    }")
        lines.append("")

        # --- Extract leaf values and sum ---
        # curr_nodes are now all negative (leaf indices).
        # Convert: leaf_index = -(node + 1) - 1 = -node - 2... no.
        # Leaf encoding: node value = -(leaf_idx + 1), so leaf_idx = -node - 1.
        # We need to gather leaf_values[-node - 1].
        # But gather indices must be non-negative, so negate and subtract 1.
        # neg_one already defined in Step 1
        lines.append(
            f"    {cfg.epi32_type} leaf_idx = _mm256_sub_epi32(neg_one, curr_nodes);"
        )
        lines.append(
            f"    {cfg.ps_type} leaf_vals = {cfg.i32gather_ps}(leaf_values, leaf_idx, 4);"
        )

        # Horizontal sum of leaf values
        lines.append(self._generate_horizontal_sum(cfg, "leaf_vals", "result"))

        lines.append("    return result;")
        lines.append("}")
        return "\n".join(lines)

    def _generate_horizontal_sum(self, cfg: SimdConfig, src: str, dst: str) -> str:
        """Generate horizontal sum code for __m256 (8 floats) or __m256d (4 doubles)."""
        ft = "float" if cfg.lanes == 8 else "double"
        store_fn = "_mm256_storeu_ps" if cfg.lanes == 8 else "_mm256_storeu_pd"
        add_fn = "_mm256_add_ps" if cfg.lanes == 8 else "_mm256_add_pd"
        permute_fn = (
            "_mm256_permute2f128_ps" if cfg.lanes == 8 else "_mm256_permute2f128_pd"
        )
        lines: list[str] = []

        if cfg.lanes == 8:
            # __m256: hadd twice + permute + final add
            lines.append(f"    {cfg.ps_type} h1 = {cfg.hadd_ps}({src}, {src});")
            lines.append(f"    {cfg.ps_type} h2 = {cfg.hadd_ps}(h1, h1);")
            lines.append(f"    {cfg.ps_type} h3 = {permute_fn}(h2, h2, 0x01);")
            lines.append(f"    {cfg.ps_type} h4 = {add_fn}(h2, h3);")
            lines.append(f"    {ft} {dst}; {store_fn}(&{dst}, h4);")
        else:
            # __m256d: hadd + permute + add
            lines.append(f"    {cfg.ps_type} h1 = {cfg.hadd_ps}({src}, {src});")
            lines.append(f"    {cfg.ps_type} h2 = {permute_fn}(h1, h1, 0x01);")
            lines.append(f"    {cfg.ps_type} h3 = {add_fn}(h1, h2);")
            lines.append(f"    {ft} {dst}; {store_fn}(&{dst}, h3);")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Scalar fallback for remainder trees
    # -----------------------------------------------------------------------

    def _generate_scalar_tree(self, tree: TreeData) -> str:
        """Generate scalar if_else function for a single tree."""
        ft = self.float_type

        lines: list[str] = []
        lines.append(f"// Scalar tree {tree.tree_id}")
        lines.append('__attribute__((optimize("O3")))')
        lines.append(f"inline {ft} predict_by_tree_{tree.tree_id}(const {ft}* fv) {{")
        lines.append("    (void)fv;")
        body = tree.get_if_else_expression(0, float_type=ft, indent=1)
        lines.append(body)
        lines.append("}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # predict() and predict_batch()
    # -----------------------------------------------------------------------

    def _generate_predict(
        self,
        trees: list[TreeData],
        full_groups: list[list[TreeData]],
        remainder_groups: list[list[TreeData]],
    ) -> str:
        ft = self.float_type
        init_val = _fmt_float(self.base_score) if self.base_score != 0.0 else "0.0f"

        lines: list[str] = []
        lines.append("/**")
        lines.append(" * Single sample prediction (SIMD forest-traversal).")
        lines.append(" * Thread-safe.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* features, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    {ft} pv = static_cast<{ft}>({init_val});")

        for i in range(len(full_groups)):
            lines.append(f"    pv += predict_by_group_{i}(features);")

        for rg in remainder_groups:
            for tree in rg:
                lines.append(f"    pv += predict_by_tree_{tree.tree_id}(features);")

        lines.append("    return pv;")
        lines.append("}")
        lines.append("")
        lines.append("/**")
        lines.append(" * Single sample prediction (vector overload).")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const std::vector<{ft}>& features) {{")
        lines.append("    return predict(features.data(), features.size());")
        lines.append("}")
        lines.append("")
        lines.append("/**")
        lines.append(" * Single sample prediction (array overload).")
        lines.append(" */")
        lines.append("template <size_t N>")
        lines.append(f"inline {ft} predict(const std::array<{ft}, N>& features) {{")
        lines.append("    return predict(features.data(), N);")
        lines.append("}")
        return "\n".join(lines)

    def _generate_batch(self) -> str:
        config = BatchPredictConfig(
            func_name="predict_batch",
            predict_call="predict",
            type_expr=self.float_type,
            use_template=False,
            include_vector_overload=True,
            is_static=False,
            has_default_nthreads=True,
            void_nthreads=False,
        )
        return self._generate_batch_predict(config)
