"""Base class for oblivious tree code generators."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from ..core.generator import BatchPredictConfig, Generator
from ..core.tree import ObliviousTreeData, TreeData, _fmt_threshold


@dataclass(frozen=True)
class ObliviousForestData:
    """所有 oblivious 树的展平数据."""

    feature_ids: list[int]  # [n_trees * depth]
    thresholds: list[float]  # [n_trees * depth]
    leaf_values: list[float]  # [n_trees * 2^depth]
    n_trees: int
    depth: int
    n_leaves_per_tree: int  # = 2^depth


def convert_trees_to_oblivious(
    trees: list[TreeData],
    max_k: int = 20,
) -> list[ObliviousTreeData]:
    """将 TreeData 列表精确转为 ObliviousTreeData 列表.

    Args:
        trees: 原始树数据列表
        max_k: 最大允许的 oblivious 深度。超限抛 ValueError。

    Returns:
        ObliviousTreeData 列表（全部精确转换）

    Raises:
        ValueError: 任意树的 k > max_k
    """
    obl_trees: list[ObliviousTreeData] = []

    for tree in trees:
        obl = tree.to_oblivious(max_k=max_k)
        obl_trees.append(obl)
        logger.debug(f"Tree {tree.tree_id}: exact k={obl.depth} (LUT={2**obl.depth})")

    return obl_trees


def merge_identical_oblivious_trees(
    obl_trees: list[ObliviousTreeData],
    *,
    use_strict_lt: bool = False,
    float_type: str = "float",
) -> list[ObliviousTreeData]:
    """Merge oblivious trees with identical split structure.

    DESIGN BACKGROUND:
        Round-7 issue c24217de recomputed equivalence classes on the
        CatBoost 500-tree depth-6 model: 500 trees collapse to 281 distinct
        six-layer (feature, threshold) classes, saving 219 trees (43.8%).
        Identical split conditions select the same leaf index for every
        sample, so the sum over class members equals one lookup into the
        elementwise sum of their leaf tables.  The only change is float32
        summation order; measured max absolute error stays within 1e-4.

    DESIGN RATIONALE:
        Key by emitted split feature indices and formatted thresholds so two
        trees merge only when their generated comparisons are identical.
        Leaf values are summed in double precision before formatting to the
        target float type.  First member order is preserved for deterministic
        output and regrouping.

    Args:
        obl_trees: Converted oblivious trees.
        use_strict_lt: Strict less-than comparison flag used for threshold
            formatting.
        float_type: Output float type ("float" or "double").

    Returns:
        List of merged trees in first-occurrence order.
    """
    if not obl_trees:
        return obl_trees
    order: list[tuple[object, ...]] = []
    first: dict[tuple[object, ...], ObliviousTreeData] = {}
    sums: dict[tuple[object, ...], list[float]] = {}
    for tree in obl_trees:
        key = (
            tuple(tree.feature_ids),
            tuple(
                _fmt_threshold(th, use_strict_lt, float_type) for th in tree.thresholds
            ),
        )
        if key not in first:
            order.append(key)
            first[key] = tree
            sums[key] = list(tree.leaf_values)
        else:
            acc = sums[key]
            for i, value in enumerate(tree.leaf_values):
                acc[i] += value
    return [
        ObliviousTreeData(
            tree_id=first[key].tree_id,
            depth=first[key].depth,
            num_leaves_original=first[key].num_leaves_original,
            feature_ids=list(first[key].feature_ids),
            thresholds=list(first[key].thresholds),
            leaf_values=sums[key],
        )
        for key in order
    ]


def flatten_oblivious_forest(
    obl_trees: list[ObliviousTreeData],
) -> ObliviousForestData:
    """将多棵 oblivious 树展平为连续数组.

    Args:
        obl_trees: ObliviousTreeData 列表 (depth 可以不一致，取最大值)

    Returns:
        ObliviousForestData 展平数据
    """
    if not obl_trees:
        raise ValueError("No trees to flatten")

    # 找最大深度
    max_depth = 0
    for t in obl_trees:
        max_depth = max(max_depth, t.depth)

    n_trees = len(obl_trees)
    n_leaves_per_tree = 2**max_depth

    feature_ids: list[int] = []
    thresholds: list[float] = []
    leaf_values: list[float] = []

    for obl in obl_trees:
        # 原始分裂条件放在低位 (bit 0..obl.depth-1)
        feature_ids.extend(obl.feature_ids)
        thresholds.extend(obl.thresholds)

        # 填充高位分裂条件 (bit obl.depth..max_depth-1)
        if obl.depth < max_depth:
            padding_depth = max_depth - obl.depth
            if obl.feature_ids:
                pad_feat = obl.feature_ids[0]
                pad_th = obl.thresholds[0]
            else:
                pad_feat = 0
                pad_th = 0.5
            feature_ids.extend([pad_feat] * padding_depth)
            thresholds.extend([pad_th] * padding_depth)

        # 叶子值: 每个原始叶子复制 2^(max_depth-obl.depth) 次
        # 高位 bits 是 don't-care，所以同一原始叶子的所有副本值相同
        if obl.depth < max_depth:
            factor = 2 ** (max_depth - obl.depth)
            if len(obl.leaf_values) > 0:
                for _ in range(factor):
                    leaf_values.extend(obl.leaf_values)
            else:
                leaf_values.extend([0.0] * n_leaves_per_tree)
        else:
            leaf_values.extend(obl.leaf_values)

    return ObliviousForestData(
        feature_ids=feature_ids,
        thresholds=thresholds,
        leaf_values=leaf_values,
        n_trees=n_trees,
        depth=max_depth,
        n_leaves_per_tree=n_leaves_per_tree,
    )


class ObliviousGenerator(Generator):
    """Oblivious 树代码生成器基类.

    子类需要实现:
        _generate_predict_function(forest_data) -> str
    """

    def __init__(
        self,
        *,
        namespace: str | None = None,
        float_type: str = "float",
        max_k: int = 20,
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        accum_double: bool = False,
        merge_identical: bool = True,
    ) -> None:
        self.namespace = namespace
        self.float_type = float_type
        self.suffix = "f" if float_type == "float" else ""
        self.max_k = max_k
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt
        # Leaf values remain float_type in storage; prediction accumulation can
        # use double to remove float32 summation drift (S6).
        self.accum_double = accum_double
        self.merge_identical = merge_identical
        self.predict_type = "double" if accum_double else float_type

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        content = self._build_header(trees)
        self._write_file(content, output_path)
        logger.info(f"Generated oblivious C++ header: {output_path}")

    def _reorder_oblivious_trees(
        self, obl_trees: list[ObliviousTreeData]
    ) -> list[ObliviousTreeData]:
        """Hook for subclasses that reorder converted trees before flattening."""
        return obl_trees

    def _build_header(self, trees: list[TreeData]) -> str:
        obl_trees = convert_trees_to_oblivious(trees, max_k=self.max_k)
        if self.merge_identical:
            obl_trees = merge_identical_oblivious_trees(
                obl_trees,
                use_strict_lt=self.use_strict_lt,
                float_type=self.float_type,
            )
        obl_trees = self._reorder_oblivious_trees(obl_trees)
        forest_data = flatten_oblivious_forest(obl_trees)

        lines: list[str] = []
        lines.append("#pragma once")
        lines.append("#include <array>")
        lines.append("#include <cstddef>")
        lines.append("#include <cstdint>")

        # 子类可以添加额外的 include
        extra_includes = self._get_extra_includes()
        lines.extend(extra_includes)
        lines.append("")

        if self.namespace:
            lines.append(f"namespace {self.namespace} {{")
            lines.append("")

        # 常量定义
        lines.append(f"static constexpr int N_TREES = {forest_data.n_trees};")
        lines.append(f"static constexpr int DEPTH = {forest_data.depth};")
        lines.append(
            f"static constexpr int N_LEAVES = {forest_data.n_leaves_per_tree};"
        )
        lines.append("")

        # 数据数组
        lines.extend(self._generate_data_arrays(forest_data))
        lines.append("")

        # predict() 函数 (子类实现)
        lines.append(self._generate_predict_function(forest_data))
        lines.append("")

        # predict() vector overload
        lines.append(self._generate_predict_vector_overload())
        lines.append("")

        # predict() array overload
        lines.append(self._generate_predict_array_overload())
        lines.append("")

        # predict_batch()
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
        lines.append(self._generate_batch_predict(config))
        lines.append("")

        if self.namespace:
            lines.append(f"}}  // namespace {self.namespace}")
            lines.append("")

        return "\n".join(lines)

    def _get_extra_includes(self) -> list[str]:
        """子类覆写以添加额外的 #include."""
        return ["#include <vector>"]

    def _generate_data_arrays(self, data: ObliviousForestData) -> list[str]:
        """生成 fi[], th[], lv[] 数据数组."""
        ft = self.float_type

        n_trees = data.n_trees
        depth = data.depth
        n_leaves = data.n_leaves_per_tree
        total_fi = n_trees * depth
        total_th = n_trees * depth
        total_lv = n_trees * n_leaves

        fi_str = ", ".join(str(v) for v in data.feature_ids)
        th_str = ", ".join(
            _fmt_threshold(v, self.use_strict_lt, self.float_type)
            for v in data.thresholds
        )
        lv_str = ", ".join(self._ff(v) for v in data.leaf_values)

        return [
            f"static const int32_t fi[{total_fi}] = {{{fi_str}}};",
            f"static const {ft} th[{total_th}] = {{{th_str}}};",
            f"static const {ft} lv[{total_lv}] = {{{lv_str}}};",
        ]

    def _ff(self, v: float) -> str:
        """格式化浮点数为合法 C++ 字面量.

        Python 的 f'{0.0:.8g}f' 产生 '0f', 这是无效 C++.
        float 保留 8 位有效数字并加 f 后缀；double 使用 17 位有效数字
        且不加 f 后缀，避免静默降精度.
        """
        suffix = self.suffix
        if v == 0.0:
            return f"0.0{suffix}"
        precision = 8 if self.float_type == "float" else 17
        s = f"{v:.{precision}g}"
        if (
            "." not in s
            and "e" not in s
            and "E" not in s
            and "inf" not in s
            and "nan" not in s
        ):
            s += ".0"
        return f"{s}{suffix}"

    @abstractmethod
    def _generate_predict_function(self, data: ObliviousForestData) -> str:
        """生成 predict() 函数体 (子类实现)."""
        ...

    def _generate_predict_vector_overload(self) -> str:
        """生成 predict(vector) 重载."""
        ft = self.float_type
        rt = self.predict_type
        return "\n".join(
            [
                "/**",
                " * Single sample prediction (vector overload).",
                " */",
                f"inline {rt} predict(const std::vector<{ft}>& features) {{",
                "    return predict(features.data(), features.size());",
                "}",
            ]
        )

    def _generate_predict_array_overload(self) -> str:
        """生成 predict(array) 重载."""
        ft = self.float_type
        rt = self.predict_type
        return "\n".join(
            [
                "/**",
                " * Single sample prediction (array overload).",
                " */",
                "template <size_t N>",
                f"inline {rt} predict(const std::array<{ft}, N>& features) {{",
                "    return predict(features.data(), N);",
                "}",
            ]
        )
