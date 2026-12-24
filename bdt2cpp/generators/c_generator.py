from __future__ import annotations

from pathlib import Path

from loguru import logger

from ..core.generator import BatchPredictConfig, Generator
from ..core.tree import TreeData, _fmt_float
from ..types import MethodType


class CGenerator(Generator):
    def __init__(
        self,
        float_type: str = "float",
        namespace: str | None = None,
        method: MethodType = "if_else",
        base_score: float = 0.0,
    ):
        self.float_type = float_type
        self.suffix = "f" if float_type == "float" else ""
        self.namespace = namespace
        self.method = method
        self.opt_level = "O3" if method == "if_else" else "Os"
        self.base_score = base_score

    @logger.catch
    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        content = self._build_header(trees)
        self._write_file(content, output_path)
        logger.info(f"Generated C header: {output_path}")

    @property
    def predict_func_name(self) -> str:
        if self.namespace:
            return f"{self.namespace}_predict"
        return "predict"

    @property
    def batch_func_name(self) -> str:
        if self.namespace:
            return f"{self.namespace}_predict_batch"
        return "predict_batch"

    def _tree_func_name(self, tree_id: int) -> str:
        if self.namespace:
            return f"{self.namespace}_tree_{tree_id}"
        return f"tree_{tree_id}"

    def _build_header(self, trees: list[TreeData]) -> str:
        lines: list[str] = []

        lines.append("#pragma once")
        lines.append("#include <stddef.h>")
        lines.append("#include <stdint.h>")
        lines.append("")

        lines.append("#ifdef __cplusplus")
        lines.append('extern "C" {')
        lines.append("#endif")
        lines.append("")

        for tree in trees:
            lines.append(self._generate_tree_function(tree))
            lines.append("")

        lines.append(self._generate_predict_function(trees))
        lines.append("")
        lines.append(self._generate_batch_predict_function(trees))

        lines.append("")
        lines.append("#ifdef __cplusplus")
        lines.append("}")
        lines.append("#endif")

        return "\n".join(lines)

    def _generate_tree_function(self, tree: TreeData) -> str:
        ft = self.float_type
        func_name = self._tree_func_name(tree.tree_id)

        if self.method == "branch_free":
            expr = tree.get_branch_free_expression(0, float_type=ft)
            return "\n".join(
                [
                    f'static inline {ft} __attribute__((optimize("Os"))) predict_by_{func_name}(const {ft}* fv, size_t n_features) {{',
                    "    (void)n_features;",
                    f"    return {expr};",
                    "}",
                ]
            )
        elif self.method == "if_else":
            body = tree.get_if_else_expression(0, float_type=ft, indent=1)
            return "\n".join(
                [
                    f'static inline {ft} __attribute__((optimize("Os"))) predict_by_{func_name}(const {ft}* fv, size_t n_features) {{',
                    "    (void)n_features;",
                    body,
                    "}",
                ]
            )
        else:
            body = tree.get_bool_opr_expression_optimized(float_type=ft)
            return "\n".join(
                [
                    f'static inline {ft} __attribute__((optimize("Os"))) predict_by_{func_name}(const {ft}* fv, size_t n_features) {{',
                    "    (void)n_features;",
                    body,
                    "}",
                ]
            )

    def _generate_predict_function(self, trees: list[TreeData]) -> str:
        ft = self.float_type
        suffix = self.suffix
        func_name = self.predict_func_name
        init_val = (
            _fmt_float(self.base_score, suffix)
            if self.base_score != 0.0
            else f"0.0{suffix}"
        )

        lines = [
            f'static inline {ft} __attribute__((optimize("Os"))) {func_name}(const {ft}* fv, size_t n_features) {{',
            f"    {ft} pv = {init_val};",
        ]

        for tree in trees:
            lines.append(
                f"    pv += predict_by_{self._tree_func_name(tree.tree_id)}(fv, n_features);"
            )

        lines.append("    return pv;")
        lines.append("}")

        return "\n".join(lines)

    def _generate_batch_predict_function(self, trees: list[TreeData]) -> str:
        config = BatchPredictConfig(
            func_name=self.batch_func_name,
            predict_call=self.predict_func_name,
            type_expr=self.float_type,
            use_template=False,
            include_vector_overload=False,
            is_static=True,
            has_default_nthreads=False,
            void_nthreads=True,
        )
        return self._generate_batch_predict(config)
