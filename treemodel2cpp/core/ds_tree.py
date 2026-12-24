"""Convert asymmetric decision tree to depth-symmetric (ds) complete binary tree.

Algorithm:
1. Find maxDepth of the original tree
2. Pad missing children with a default leaf (value=0)
3. Result: complete binary tree stored as flat arrays using heap indexing
   - Node i has children 2i+1 (left) and 2i+2 (right)
   - Total nodes = 2^(maxDepth+1) - 1
   - Internal nodes = 2^maxDepth - 1
   - Leaves = 2^maxDepth

Key property: every path has exactly maxDepth decisions, so path index
uniquely identifies a leaf (same as oblivious trees). But unlike oblivious
trees, each node can use a different feature/threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

from treemodel2cpp.core.tree import TreeData


@dataclass
class DSTreeData:
    """Depth-symmetric complete binary tree.

    Stored as flat arrays using heap indexing (node 0 = root).
    Node i: left child = 2i+1, right child = 2i+2.
    Internal nodes: indices 0 .. n_internal-1
    Leaves: indices n_internal .. n_total-1

    Attributes:
        tree_id: Original tree ID
        max_depth: Maximum depth (all paths have this depth)
        n_internal: Number of internal nodes = 2^max_depth - 1
        n_leaves: Number of leaves = 2^max_depth
        feat_ids: Feature IDs for internal nodes [n_internal]
        thresholds: Thresholds for internal nodes [n_internal]
        leaf_values: Leaf prediction values [n_leaves]
    """

    tree_id: int
    max_depth: int
    n_internal: int
    n_leaves: int
    feat_ids: list[int]
    thresholds: list[float]
    leaf_values: list[float]

    def __post_init__(self) -> None:
        assert len(self.feat_ids) == self.n_internal, (
            f"feat_ids len {len(self.feat_ids)} != n_internal {self.n_internal}"
        )
        assert len(self.thresholds) == self.n_internal
        assert len(self.leaf_values) == self.n_leaves


def tree_to_ds(tree: TreeData) -> DSTreeData:
    """Convert TreeData to depth-symmetric complete binary tree.

    Pads missing children with default leaf (value=0).
    """
    max_depth = tree._compute_max_depth()
    n_internal = (1 << max_depth) - 1
    n_leaves = 1 << max_depth

    feat_ids = [0] * n_internal
    thresholds = [0.5] * n_internal
    leaf_values = [0.0] * n_leaves

    if max_depth == 0:
        return DSTreeData(
            tree_id=tree.tree_id,
            max_depth=0,
            n_internal=0,
            n_leaves=1,
            feat_ids=[],
            thresholds=[],
            leaf_values=[tree.leaf_value[0]],
        )

    def traverse(node_id: int, ds_idx: int, depth: int) -> None:
        if depth == max_depth:
            leaf_pos = ds_idx - n_internal
            if node_id < 0:
                leaf_idx = -node_id - 1
                leaf_values[leaf_pos] = tree.leaf_value[leaf_idx]
            else:
                pass
            return

        if node_id < 0:
            leaf_idx = -node_id - 1
            val = tree.leaf_value[leaf_idx]
            _fill_subtree(ds_idx, depth, val)
            return

        feat_ids[ds_idx] = int(tree.split_feature[node_id])
        thresholds[ds_idx] = float(tree.threshold[node_id])

        traverse(tree.left_child[node_id], 2 * ds_idx + 1, depth + 1)
        traverse(tree.right_child[node_id], 2 * ds_idx + 2, depth + 1)

    def _fill_subtree(ds_idx: int, depth: int, val: float) -> None:
        if depth == max_depth:
            leaf_pos = ds_idx - n_internal
            leaf_values[leaf_pos] = val
            return
        feat_ids[ds_idx] = 0
        thresholds[ds_idx] = 0.5
        _fill_subtree(2 * ds_idx + 1, depth + 1, val)
        _fill_subtree(2 * ds_idx + 2, depth + 1, val)

    traverse(0, 0, 0)

    return DSTreeData(
        tree_id=tree.tree_id,
        max_depth=max_depth,
        n_internal=n_internal,
        n_leaves=n_leaves,
        feat_ids=feat_ids,
        thresholds=thresholds,
        leaf_values=leaf_values,
    )


def predict_ds_scalar(
    ds: DSTreeData, features: list[float], use_strict_lt: bool = False
) -> float:
    """Scalar prediction using ds tree (for verification)."""
    if ds.max_depth == 0:
        return ds.leaf_values[0]
    node = 0
    for _ in range(ds.max_depth):
        cmp = (
            features[ds.feat_ids[node]] < ds.thresholds[node]
            if use_strict_lt
            else features[ds.feat_ids[node]] <= ds.thresholds[node]
        )
        if cmp:
            node = 2 * node + 1
        else:
            node = 2 * node + 2
    leaf_pos = node - ds.n_internal
    return ds.leaf_values[leaf_pos]


def predict_original_scalar(tree: TreeData, features: list[float]) -> float:
    """Scalar prediction using original tree (for verification)."""
    if tree.num_leaves == 1:
        return tree.leaf_value[0]
    node = 0
    while node >= 0:
        cmp = (
            features[tree.split_feature[node]] < tree.threshold[node]
            if tree.use_strict_lt
            else features[tree.split_feature[node]] <= tree.threshold[node]
        )
        if cmp:
            node = tree.left_child[node]
        else:
            node = tree.right_child[node]
    leaf_idx = -node - 1
    return tree.leaf_value[leaf_idx]
