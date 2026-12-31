"""
C++ code generator for treemodel2cpp with OpenMP support and tree grouping optimization.
"""

from __future__ import annotations

from pathlib import Path
from loguru import logger

from ..core.generator import BatchPredictConfig, Generator
from ..core.tree import TreeData, _fmt_float
from ..types import MethodType


class CPPGenerator(Generator):
    """C++ code generator with tree grouping optimization.

    Tree grouping reduces function call overhead and improves instruction cache efficiency.
    Multiple trees are combined into a single function, reducing total function calls.

    Grouping strategy:
    - depth <= 5: 20 trees/group (small trees, code fits in cache)
    - depth 6-8: 10 trees/group (medium trees, balanced)
    - depth >= 9: 5 trees/group (large trees, avoid oversized functions)
    """

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        method: MethodType = "if_else",
        group_size: int | None = None,
        base_score: float = 0.0,
        accum_double: bool = False,
    ):
        self.namespace = namespace
        self.float_type = float_type
        self.method = method
        self.group_size = group_size
        self.base_score = base_score
        self.accum_double = accum_double
        self.suffix = "f" if float_type == "float" else ""

        if group_size is not None and group_size < 0:
            raise ValueError(f"group_size must be >= 0, got {group_size}")

    @logger.catch
    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        content = self._build_header(trees)
        self._write_file(content, output_path)
        logger.info(f"Generated C++ header: {output_path}")

    def _calculate_optimal_group_size(self, trees: list[TreeData]) -> int:
        """Calculate optimal group size based on tree depth.

        Strategy:
        - depth <= 5: 20 trees/group
        - depth 6-8: 10 trees/group
        - depth >= 9: 5 trees/group

        Rationale:
        - Smaller trees have less code, can group more
        - Larger trees have more code, group less to avoid oversized functions
        - Target: each group function should fit in L1 instruction cache (~32KB)
        """
        if self.group_size is not None:
            return self.group_size

        if not trees:
            return 1

        # Estimate average depth from number of leaves
        # depth ≈ log2(num_leaves)
        avg_leaves = sum(t.num_leaves for t in trees) / len(trees)
        avg_depth = 0 if avg_leaves <= 1 else int(avg_leaves).bit_length() - 1

        # Adaptive grouping based on depth
        if avg_depth <= 5:
            return 20
        elif avg_depth <= 8:
            return 10
        else:
            return 5

    def _group_trees(
        self, trees: list[TreeData], group_size: int
    ) -> list[list[TreeData]]:
        """Group trees into chunks of specified size."""
        if group_size <= 0:
            # No grouping: each tree in its own group
            return [[tree] for tree in trees]

        groups = []
        for i in range(0, len(trees), group_size):
            groups.append(trees[i : i + group_size])
        return groups

    def _build_header(self, trees: list[TreeData]) -> str:
        lines: list[str] = []

        lines.append("#pragma once")
        lines.append("#include <array>")
        lines.append("#include <cstddef>")
        lines.append("#include <cstdint>")
        lines.append("#include <vector>")
        lines.append("")

        if self.namespace:
            lines.append(f"namespace {self.namespace} {{")
            lines.append("")

        # Calculate optimal group size
        group_size = self._calculate_optimal_group_size(trees)
        groups = self._group_trees(trees, group_size)

        logger.info(
            f"Grouping {len(trees)} trees into {len(groups)} groups (size={group_size})"
        )

        opt = self._select_opt_level(groups)

        # Generate group functions
        for group_idx, group in enumerate(groups):
            lines.append(self._generate_group_function(group, group_idx, opt))
            lines.append("")

        lines.append(self._generate_predict_function(groups, opt))
        lines.append("")
        lines.append(self._generate_batch_predict_function(trees))

        if self.namespace:
            lines.append("}")

        return "\n".join(lines)

    def _select_opt_level(self, groups: list[list[TreeData]]) -> str:
        """Select the per-function GCC optimization attribute for this forest.

        DESIGN BACKGROUND:
            H13 (0.3.1) unconditionally switched branch_free/if_else traversal
            functions from Os to O3. QA re-verification on xgboost 3.5.0
            500-tree depth-6 models (no single-leaf trees) measured a 17%
            single-sample slowdown and +54.5% instructions (44,596 -> 68,883).
        DESIGN RATIONALE:
            O3 only pays off when constant folding actually removes traversal
            code from a multi-tree group (single-leaf trees folded into the
            group accumulator).  The predicate is deterministic from the
            generated forest structure (no numeric threshold): O3 iff at least
            one multi-tree group contains a single-leaf constant tree, else
            keep the 0.3.0 Os baseline.  bool_opr always keeps Os.
        EVIDENCE:
            check-treemodel2cpp issue 20261231-085933-a5c43d4c
            (signature treemodel2cpp-0.3.1-h13-regression-xgboost35-20261231).
        """
        if self.method not in ("if_else", "branch_free"):
            return "Os"
        has_folded_constant = any(
            len(group) > 1 and any(t.num_leaves == 1 for t in group) for group in groups
        )
        return "O3" if has_folded_constant else "Os"

    def _generate_group_function(
        self, group: list[TreeData], group_idx: int, opt: str
    ) -> str:
        """Generate a function that predicts for a group of trees.

        For group_size=1, this is equivalent to a single tree function.
        For group_size>1, multiple trees are combined into one function.
        """
        ft = self.float_type
        suffix = self.suffix

        if len(group) == 1:
            # Single tree: use original single-tree function format
            tree = group[0]
            return self._generate_tree_function(tree, opt)

        # Multiple trees: combine into one function.  Fold constant
        # (single-leaf) trees at generation time into the initial accumulator
        # so the common H13 case emits no redundant additions.
        constant_trees = [t for t in group if t.num_leaves == 1]
        non_constant = [t for t in group if t.num_leaves != 1]
        constant_sum = sum(t.leaf_value[0] for t in constant_trees)

        ret_type = "double" if self.accum_double else "T"
        if not non_constant:
            lit = _fmt_float(constant_sum, suffix)
            cast = "double" if self.accum_double else "T"
            return "\n".join(
                [
                    "template <typename T>",
                    f'__attribute__((optimize("{opt}")))',
                    f"inline {ret_type} predict_by_group_{group_idx}(const T* fv) {{",
                    "    (void)fv;",
                    f"    return static_cast<{cast}>({lit});",
                    "}",
                ]
            )

        tree_exprs = []
        for tree in non_constant:
            # branch_free/if_else/bool_opr grouped mode all use ternary style
            expr = tree.get_branch_free_expression(0, float_type=ft)
            tree_exprs.append(f"    pv += {expr};")

        tree_exprs_str = "\n".join(tree_exprs)
        const_lit = _fmt_float(constant_sum, suffix)
        if self.accum_double:
            acc_init = f"static_cast<double>({const_lit})"
        else:
            acc_init = f"static_cast<T>({const_lit})"
        return "\n".join(
            [
                "template <typename T>",
                f'__attribute__((optimize("{opt}")))',
                f"inline {ret_type} predict_by_group_{group_idx}(const T* fv) {{",
                "    (void)fv;",
                f"    {ret_type} pv = {acc_init};",
                tree_exprs_str,
                "    return pv;",
                "}",
            ]
        )

    def _generate_tree_function(self, tree: TreeData, opt: str) -> str:
        ft = self.float_type

        if self.method == "branch_free":
            expr = tree.get_branch_free_expression(0, float_type=ft)
            return "\n".join(
                [
                    "template <typename T>",
                    f'__attribute__((optimize("{opt}")))',
                    f"inline T predict_by_tree_{tree.tree_id}(const T* fv) {{",
                    "    (void)fv;",
                    f"    return {expr};",
                    "}",
                ]
            )
        elif self.method == "if_else":
            body = tree.get_if_else_expression(0, float_type=ft, indent=1)
            return "\n".join(
                [
                    "template <typename T>",
                    f'__attribute__((optimize("{opt}")))',
                    f"inline T predict_by_tree_{tree.tree_id}(const T* fv) {{",
                    "    (void)fv;",
                    body,
                    "}",
                ]
            )
        else:  # bool_opr
            body = tree.get_bool_opr_expression_optimized(float_type=ft)
            return "\n".join(
                [
                    "template <typename T>",
                    f'__attribute__((optimize("{opt}")))',
                    f"inline T predict_by_tree_{tree.tree_id}(const T* fv) {{",
                    "    (void)fv;",
                    body,
                    "}",
                ]
            )

    def _generate_predict_function(self, groups: list[list[TreeData]], opt: str) -> str:
        suffix = self.suffix

        if len(groups) == len([t for g in groups for t in g]):
            tree_calls = []
            for group in groups:
                if len(group) == 1:
                    tree_calls.append(
                        f"    pv += predict_by_tree_{group[0].tree_id}(features);"
                    )
            tree_calls_str = "\n".join(tree_calls)
        else:
            group_calls = [
                f"    pv += predict_by_group_{i}(features);" for i in range(len(groups))
            ]
            tree_calls_str = "\n".join(group_calls)

        init_val = (
            _fmt_float(self.base_score, suffix)
            if self.base_score != 0.0
            else f"0.0{suffix}"
        )

        ret_type = "double" if self.accum_double else "T"
        acc_init = (
            f"static_cast<double>({init_val})"
            if self.accum_double
            else f"static_cast<T>({init_val})"
        )
        return "\n".join(
            [
                "/**",
                " * Single sample prediction.",
                " * Thread-safe: can be called concurrently from multiple threads.",
                " * ",
                " * @param features Pointer to feature array",
                " * @param n_features Number of features (for bounds checking)",
                " * @return Prediction value",
                " */",
                "template <typename T>",
                f'__attribute__((optimize("{opt}")))',
                f"inline {ret_type} predict(const T* features, size_t n_features) {{",
                "    (void)n_features;",
                f"    {ret_type} pv = {acc_init};",
                tree_calls_str,
                "    return pv;",
                "}",
                "",
                "/**",
                " * Single sample prediction (vector overload).",
                " */",
                "template <typename T>",
                f'__attribute__((optimize("{opt}")))',
                f"inline {ret_type} predict(const std::vector<T>& features) {{",
                "    return predict(features.data(), features.size());",
                "}",
                "",
                "/**",
                " * Single sample prediction (array overload).",
                " */",
                "template <typename T, size_t N>",
                f'__attribute__((optimize("{opt}")))',
                f"inline {ret_type} predict(const std::array<T, N>& features) {{",
                "    return predict(features.data(), N);",
                "}",
            ]
        )

    def _generate_batch_predict_function(self, trees: list[TreeData]) -> str:
        config = BatchPredictConfig(
            func_name="predict_batch",
            predict_call="predict",
            type_expr="T",
            use_template=True,
            include_vector_overload=True,
            is_static=False,
            has_default_nthreads=True,
            void_nthreads=False,
        )
        return self._generate_batch_predict(config)
