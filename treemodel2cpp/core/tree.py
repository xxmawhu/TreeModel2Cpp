from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING


FLOAT_SUFFIX = {"float": "f", "double": ""}


def _cmp_op(use_strict_lt: bool) -> str:
    """Return comparison operator string based on model semantics."""
    return "<" if use_strict_lt else "<="


def _next_float32(v: float, *, up: bool) -> float:
    bits = struct.unpack("!I", struct.pack("!f", v))[0]
    if v == 0.0:
        nxt = 0x00000001 if up else 0x80000001
        return struct.unpack("!f", struct.pack("!I", nxt))[0]
    if v > 0.0:
        bits = bits + 1 if up else bits - 1
    else:
        bits = bits - 1 if up else bits + 1
    return struct.unpack("!f", struct.pack("!I", bits))[0]


def _float32_threshold(v: float, use_strict_lt: bool) -> float:
    """Return float32 threshold with identical split results for float32 inputs.

    Generated headers take ``const float*`` features. Comparing a float32 value
    against a float64 model threshold (stored in float32 data arrays or emitted
    as an ``f`` literal) rounds the threshold and can move a float32 feature
    value across the boundary (observed for LightGBM thresholds such as
    64.92500000000003 where the feature value 64.925 is representable).
    For ``fv <= th`` (LightGBM) the largest float32 <= th is equivalent; for
    ``fv < th`` the smallest float32 >= th is equivalent.
    """
    nearest = struct.unpack("!f", struct.pack("!f", v))[0]
    if use_strict_lt:
        return nearest if nearest >= v else _next_float32(nearest, up=True)
    return nearest if nearest <= v else _next_float32(nearest, up=False)


def _fmt_float(v: float, suffix: str) -> str:
    s = f"{v:.8g}"
    if (
        "." not in s
        and "e" not in s
        and "E" not in s
        and "inf" not in s
        and "nan" not in s
    ):
        s += ".0"
    return f"{s}{suffix}"


def _fmt_threshold(v: float, use_strict_lt: bool, float_type: str) -> str:
    """Format a split threshold preserving exact model semantics."""
    if float_type == "double":
        s = f"{v:.17g}"
        suffix = ""
    else:
        s = f"{_float32_threshold(v, use_strict_lt):.9g}"
        suffix = "f"
    if (
        "." not in s
        and "e" not in s
        and "E" not in s
        and "inf" not in s
        and "nan" not in s
    ):
        s += ".0"
    return f"{s}{suffix}"


if TYPE_CHECKING:
    pass


@dataclass
class LeafPath:
    leaf_idx: int
    value: float
    conditions: list[tuple[int, float, bool]] = field(default_factory=list)


@dataclass
class ObliviousTreeData:
    """对称 (Oblivious) 树的数据表示。

    通过 leaf padding 从非对称树转换而来。
    每层使用相同的 split feature 和 threshold，
    叶子使用 2^depth 个元素的 LUT 查找表。

    Attributes:
        tree_id: 树的 ID
        depth: 树的深度
        num_leaves_original: 原始树的叶子数 (padding 前)
        feature_ids: 每层的 split feature index, 长度 = depth
        thresholds: 每层的 split threshold, 长度 = depth
        leaf_values: LUT 叶子值 (已 padding), 长度 = 2^depth
    """

    tree_id: int
    depth: int
    num_leaves_original: int
    feature_ids: list[int] = field(default_factory=list)
    thresholds: list[float] = field(default_factory=list)
    leaf_values: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        expected = 2**self.depth
        if len(self.feature_ids) != self.depth:
            raise ValueError(
                f"ObliviousTree {self.tree_id}: feature_ids length "
                f"{len(self.feature_ids)} != depth {self.depth}"
            )
        if len(self.thresholds) != self.depth:
            raise ValueError(
                f"ObliviousTree {self.tree_id}: thresholds length "
                f"{len(self.thresholds)} != depth {self.depth}"
            )
        if len(self.leaf_values) != expected:
            raise ValueError(
                f"ObliviousTree {self.tree_id}: leaf_values length "
                f"{len(self.leaf_values)} != 2^{self.depth}={expected}"
            )


@dataclass
class TreeData:
    """Decision tree data representation.

    Attributes:
        tree_id: Tree identifier
        num_leaves: Number of leaf nodes
        split_feature: Feature indices for internal nodes
        threshold: Split thresholds for internal nodes
        left_child: Left child indices for internal nodes (negative = leaf)
        right_child: Right child indices for internal nodes (negative = leaf)
        leaf_value: Leaf prediction values
        use_strict_lt: Use strict less-than (<) comparison instead of <=
            - XGBoost: True (feature < threshold → left)
            - LightGBM: False (feature <= threshold → left)
            - CatBoost: True (feature < threshold → left)
    """

    tree_id: int
    num_leaves: int
    split_feature: list[int] = field(default_factory=list)
    threshold: list[float] = field(default_factory=list)
    left_child: list[int] = field(default_factory=list)
    right_child: list[int] = field(default_factory=list)
    leaf_value: list[float] = field(default_factory=list)
    use_strict_lt: bool = False  # XGBoost/CatBoost use <, LightGBM uses <=
    # Per-internal-node NaN routing: True = NaN goes to left child,
    # False = NaN goes to right child, None = no explicit missing metadata.
    # Default empty list means all nodes use the natural comparison fallback.
    missing_left: list[bool | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        n_internal = self.num_leaves - 1
        expected = {
            "split_feature": n_internal,
            "threshold": n_internal,
            "left_child": n_internal,
            "right_child": n_internal,
        }
        for name, exp_len in expected.items():
            actual = len(getattr(self, name))
            if actual != exp_len:
                raise ValueError(
                    f"Tree {self.tree_id}: {name} has {actual}, expected {exp_len}"
                )
        if len(self.leaf_value) != self.num_leaves:
            raise ValueError(
                f"Tree {self.tree_id}: leaf_value has {len(self.leaf_value)}, expected {self.num_leaves}"
            )
        if self.missing_left and len(self.missing_left) != n_internal:
            raise ValueError(
                f"Tree {self.tree_id}: missing_left has {len(self.missing_left)}, expected {n_internal}"
            )

    @property
    def has_missing_routing(self) -> bool:
        return any(v is not None for v in self.missing_left)

    @property
    def oblivious_missing_safe(self) -> bool:
        """True when every routed node can use the oblivious NaN-false bit.

        Oblivious indices compute right=1 with a comparison that is false for
        NaN, so NaN naturally goes left (bit 0).  That matches only nodes whose
        missing direction is explicitly left (True).  Any right-routed or
        unspecified node needs the traversal expression path instead.
        """
        if not self.has_missing_routing:
            return True
        return all(v is True for v in self.missing_left)

    def _left_condition(self, node_id: int, fv: str, th: str) -> str:
        cmp = f"{fv} {_cmp_op(self.use_strict_lt)} {th}"
        missing_left = (
            self.missing_left[node_id] if node_id < len(self.missing_left) else None
        )
        if missing_left is True:
            # NaN fails all ordered comparisons; route it to the left child.
            return f"(({fv} != {fv}) || ({cmp}))"
        return f"({cmp})"

    def get_branch_free_expression(
        self, node_id: int = 0, array_name: str = "fv", float_type: str = "float"
    ) -> str:
        suffix = FLOAT_SUFFIX.get(float_type, "")

        if self.num_leaves == 1:
            return _fmt_float(self.leaf_value[0], suffix)
        if node_id < 0:
            return _fmt_float(self.leaf_value[-node_id - 1], suffix)

        feat = int(self.split_feature[node_id])
        fv = f"{array_name}[{feat}]"
        th = _fmt_threshold(self.threshold[node_id], self.use_strict_lt, float_type)
        left = self.get_branch_free_expression(
            self.left_child[node_id], array_name, float_type
        )
        right = self.get_branch_free_expression(
            self.right_child[node_id], array_name, float_type
        )
        cond = self._left_condition(node_id, fv, th)

        return f"{cond} ? ({left}) : ({right})"

    def get_if_else_expression(
        self,
        node_id: int = 0,
        array_name: str = "fv",
        float_type: str = "float",
        indent: int = 0,
    ) -> str:
        suffix = FLOAT_SUFFIX.get(float_type, "")
        sp = "    " * indent

        if self.num_leaves == 1:
            return f"{sp}return {_fmt_float(self.leaf_value[0], suffix)};"
        if node_id < 0:
            return f"{sp}return {_fmt_float(self.leaf_value[-node_id - 1], suffix)};"

        feat = int(self.split_feature[node_id])
        fv = f"{array_name}[{feat}]"
        th = _fmt_threshold(self.threshold[node_id], self.use_strict_lt, float_type)
        left = self.get_if_else_expression(
            self.left_child[node_id], array_name, float_type, indent + 1
        )
        right = self.get_if_else_expression(
            self.right_child[node_id], array_name, float_type, indent + 1
        )
        cond = self._left_condition(node_id, fv, th)

        return f"{sp}if {cond} {{\n{left}\n{sp}}} else {{\n{right}\n{sp}}}"

    def _collect_leaf_paths(
        self,
        node_id: int = 0,
        path: list[tuple[int, float, bool]] | None = None,
    ) -> list[LeafPath]:
        if path is None:
            path = []

        if self.num_leaves == 1:
            return [LeafPath(0, self.leaf_value[0], [])]
        if node_id < 0:
            idx = -node_id - 1
            return [LeafPath(idx, self.leaf_value[idx], list(path))]

        feat = int(self.split_feature[node_id])
        th = self.threshold[node_id]
        left = self._collect_leaf_paths(
            self.left_child[node_id], path + [(feat, th, True)]
        )
        right = self._collect_leaf_paths(
            self.right_child[node_id], path + [(feat, th, False)]
        )
        return left + right

    def _collect_leaf_paths_with_node_id(
        self,
        node_id: int = 0,
        path: list[tuple[int, int, float, bool]] | None = None,
    ) -> list[tuple[int, float, list[tuple[int, int, float, bool]]]]:
        """
        收集所有叶子路径，包含节点ID。

        Returns:
            List of (leaf_idx, leaf_value, [(node_id, feat, threshold, go_left), ...])
        """
        if path is None:
            path = []

        if self.num_leaves == 1:
            return [(0, self.leaf_value[0], [])]
        if node_id < 0:
            idx = -node_id - 1
            return [(idx, self.leaf_value[idx], list(path))]

        feat = int(self.split_feature[node_id])
        th = self.threshold[node_id]
        left = self._collect_leaf_paths_with_node_id(
            self.left_child[node_id], path + [(node_id, feat, th, True)]
        )
        right = self._collect_leaf_paths_with_node_id(
            self.right_child[node_id], path + [(node_id, feat, th, False)]
        )
        return left + right

    def get_bool_opr_expression_optimized(
        self, array_name: str = "fv", float_type: str = "float"
    ) -> str:
        """
        优化 bool_opr 表达式:
        - 预定义所有内部节点的 bool 变量
        - 使用 ! 操作符避免重复计算
        - 提高可读性
        """
        suffix = FLOAT_SUFFIX.get(float_type, "")

        if self.num_leaves == 1:
            return f"return {_fmt_float(self.leaf_value[0], suffix)};"

        bool_decls: list[str] = []
        for i in range(self.num_leaves - 1):
            feat = int(self.split_feature[i])
            th = _fmt_threshold(self.threshold[i], self.use_strict_lt, float_type)
            fv = f"{array_name}[{feat}]"
            cond = self._left_condition(i, fv, th)
            bool_decls.append(f"    bool n{i} = {cond};")

        # 构建表达式
        terms: list[str] = []
        leaf_paths = self._collect_leaf_paths_with_node_id()
        for leaf_idx, leaf_val, conditions in leaf_paths:
            val = _fmt_float(leaf_val, suffix)
            if not conditions:
                terms.append(val)
                continue

            conds: list[str] = []
            for node_id, feat, threshold, go_left in conditions:
                cond = f"n{node_id}" if go_left else f"!n{node_id}"
                conds.append(cond)

            terms.append(f"({val}) * " + " * ".join(conds))

        bool_decl_str = "\n".join(bool_decls)
        expr_str = " + ".join(terms)
        return f"{bool_decl_str}\n    return {expr_str};"

    def _compute_max_depth(self) -> int:
        """从树结构推算最大深度；单叶树深度为 0."""
        if self.num_leaves <= 1 or not self.left_child:
            return 0
        max_d = [0]

        def traverse(node_id: int, d: int) -> None:
            if node_id < 0:
                max_d[0] = max(max_d[0], d)
                return
            traverse(self.left_child[node_id], d + 1)
            traverse(self.right_child[node_id], d + 1)

        traverse(0, 0)
        return max_d[0]

    def _is_oblivious_tree(self) -> bool:
        """检测树是否已经是Oblivious的（每层只用一个feature）."""
        level_feats: dict[int, set[int]] = {}

        def collect(node_id: int, d: int) -> None:
            if node_id < 0:
                return

            level_feats.setdefault(d, set())
            level_feats[d].add(self.split_feature[node_id])

            collect(self.left_child[node_id], d + 1)
            collect(self.right_child[node_id], d + 1)

        collect(0, 0)

        # 检查每层是否只用一个feature
        for d, feats in level_feats.items():
            if len(feats) > 1:
                return False

        return True

    def to_oblivious_full_path(self) -> ObliviousTreeData:
        """全路径填充算法：精确转换非对称树为对称树。

        核心算法：
        1. 收集所有分裂条件 (feat, th)，去重形成序列 S
        2. 对每个 LUT 索引 idx (0 到 2^k-1)：
           a. 构造"虚拟样本"的特征值，使其满足 idx 对应的所有条件
           b. 用虚拟样本在原树遍历，找到叶子值
           c. 填充到 LUT[idx]

        Returns:
            ObliviousTreeData: 对称树数据（精确转换，无精度损失）
        """
        if self.num_leaves <= 1:
            return ObliviousTreeData(
                tree_id=self.tree_id,
                depth=0,
                num_leaves_original=self.num_leaves,
                feature_ids=[],
                thresholds=[],
                leaf_values=[self.leaf_value[0]],
            )

        # Step 1: 收集所有分裂条件，去重
        splits_raw: list[tuple[int, float]] = []
        for node_id in range(self.num_leaves - 1):
            feat = int(self.split_feature[node_id])
            th = float(self.threshold[node_id])
            splits_raw.append((feat, th))

        unique_splits: list[tuple[int, float]] = []
        seen: set[tuple[int, float]] = set()
        for s in splits_raw:
            if s not in seen:
                seen.add(s)
                unique_splits.append(s)

        k = len(unique_splits)
        feature_ids = [s[0] for s in unique_splits]
        thresholds = [s[1] for s in unique_splits]

        # 找出需要多少个特征
        # Step 2: 对每个 idx，构造虚拟样本并遍历原树
        n_lut = 2**k
        lut: list[float] = [0.0] * n_lut

        for idx in range(n_lut):
            # 构造虚拟样本的特征值：按特征聚合全部 go_left / go_right 约束。
            # 同一特征可能在多个分裂层出现，不能逐条覆盖（旧实现会丢弃先前约束）。
            left_max: dict[int, float] = {}
            right_max: dict[int, float] = {}
            for split_idx, (feat, th) in enumerate(unique_splits):
                go_left = (idx & (1 << split_idx)) == 0
                if go_left:
                    if feat not in left_max or th < left_max[feat]:
                        left_max[feat] = th
                else:
                    if feat not in right_max or th > right_max[feat]:
                        right_max[feat] = th

            virtual_sample: dict[int, float] = {}
            feasible = True
            for feat in set(left_max) | set(right_max):
                upper = left_max.get(feat)
                lower = right_max.get(feat)
                if upper is not None and lower is not None:
                    # strict_lt: 左 v<th、右 v>=th；default: 左 v<=th、右 v>th
                    if lower >= upper:
                        feasible = False
                        break
                    virtual_sample[feat] = lower if self.use_strict_lt else upper
                elif upper is not None:
                    virtual_sample[feat] = (
                        math.nextafter(upper, -math.inf)
                        if self.use_strict_lt
                        else upper
                    )
                else:
                    assert lower is not None
                    virtual_sample[feat] = (
                        lower if self.use_strict_lt else math.nextafter(lower, math.inf)
                    )

            if not feasible:
                # 同一特征无任何实数值可同时满足该位组合，属不可达 LUT 项
                lut[idx] = 0.0
                continue

            # 用虚拟样本遍历原树
            current_node = 0
            while current_node >= 0:
                feat = int(self.split_feature[current_node])
                th = float(self.threshold[current_node])

                if feat in virtual_sample:
                    cmp = (
                        virtual_sample[feat] < th
                        if self.use_strict_lt
                        else virtual_sample[feat] <= th
                    )
                    if cmp:
                        current_node = self.left_child[current_node]
                    else:
                        current_node = self.right_child[current_node]
                else:
                    # 虚拟样本没有这个特征的值
                    # 默认走 left
                    current_node = self.left_child[current_node]

            leaf_idx = -current_node - 1
            lut[idx] = self.leaf_value[leaf_idx]

        return ObliviousTreeData(
            tree_id=self.tree_id,
            depth=k,
            num_leaves_original=self.num_leaves,
            feature_ids=feature_ids,
            thresholds=thresholds,
            leaf_values=lut,
        )

    def get_oblivious_k(self) -> int:
        """获取全路径填充算法的 k 值（不执行转换）。

        k = 树中不同 (feature_id, threshold) 组合的数量。
        转换后 LUT 大小 = 2^k 个 float。

        Returns:
            k 值。单叶子树返回 0。
        """
        if self.num_leaves <= 1:
            return 0
        seen: set[tuple[int, float]] = set()
        for node_id in range(self.num_leaves - 1):
            feat = int(self.split_feature[node_id])
            th = float(self.threshold[node_id])
            seen.add((feat, th))
        return len(seen)

    def to_oblivious(self, max_k: int = 20) -> ObliviousTreeData:
        """精确转换非对称树为对称树 (Oblivious)。

        使用全路径填充算法，保证预测结果与原始树完全一致。
        如果 k > max_k，抛出 ValueError（LUT 过大，不可行）。

        调用 get_oblivious_k() 可预先获取 k 值，判断是否适合使用 oblivious 方法。

        Args:
            max_k: 最大允许的 oblivious 深度。LUT = 2^k 个 float。
                   k=20 时 LUT=1M 条目 (4MB float)，适合 L2 Cache。
                   建议范围: 12 (L1) ~ 20 (L2)。

        Returns:
            ObliviousTreeData: 对称树数据（精确转换，无精度损失）

        Raises:
            ValueError: k > max_k 时，LUT 过大无法放入缓存
        """
        result = self.to_oblivious_full_path()
        if result.depth > max_k:
            lut_mb = (2**result.depth * 4) / (1024 * 1024)
            raise ValueError(
                f"Tree {self.tree_id}: full_path k={result.depth} > max_k={max_k}. "
                f"LUT size = 2^{result.depth} = {2**result.depth} entries ({lut_mb:.1f} MB). "
                f"Use get_oblivious_k() to check k before calling to_oblivious(). "
                f"Consider using method='if_else' or method='branch_free' instead."
            )
        return result


MISSING_TRAVERSAL_METHODS = ("branch_free", "if_else")
MISSING_OBLIVIOUS_METHODS = (
    "oblivious_scalar",
    "oblivious_simd",
    "oblivious_hybrid",
    "oblivious_hybrid_blend",
    "oblivious_simd_blend_regroup",
    "oblivious_hybrid_blend_regroup",
)


def missing_routing_method_ok(trees: list[TreeData], method: str) -> bool:
    """Return True if ``method`` can honour parsed NaN missing routing."""
    if not any(t.has_missing_routing for t in trees):
        return True
    if method in MISSING_TRAVERSAL_METHODS:
        return True
    if method in MISSING_OBLIVIOUS_METHODS:
        return all(t.oblivious_missing_safe for t in trees)
    return False


def missing_routing_rejection_message(trees: list[TreeData], method: str) -> str:
    return (
        f"method='{method}' cannot represent NaN missing-value routing for this "
        "model; use method='branch_free' or method='if_else' (or method='auto', "
        "which falls back to branch_free when missing routing is present)."
    )
