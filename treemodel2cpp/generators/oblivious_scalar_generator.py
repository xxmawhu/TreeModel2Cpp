"""Oblivious scalar (LUT lookup) C++ code generator."""

from __future__ import annotations

from .oblivious_generator import ObliviousForestData, ObliviousGenerator


class ObliviousScalarGenerator(ObliviousGenerator):
    """生成标量 LUT 查表版 C++ 代码.

    算法:
        for each tree:
            idx = 0
            for d in 0..DEPTH-1:
                idx |= (features[fi[t*DEPTH+d]] > th[t*DEPTH+d]) << d
            sum += lv[t*N_LEAVES + idx]

    特点:
        - 极小的指令缓存占用 (~150 bytes)
        - 数据驱动循环, 硬件预取友好
        - 无 SIMD 依赖, 任何平台可用
    """

    def __init__(
        self,
        *,
        namespace: str | None = None,
        float_type: str = "float",
        max_k: int = 20,
        base_score: float = 0.0,
        use_strict_lt: bool = False,
    ) -> None:
        super().__init__(
            namespace=namespace,
            float_type=float_type,
            max_k=max_k,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
        )

    def _generate_predict_function(self, data: ObliviousForestData) -> str:
        ft = self.float_type
        sfx = self.suffix
        init_val = f"{self.base_score}{sfx}" if self.base_score != 0.0 else f"0.0{sfx}"

        # LightGBM (<=): bit=1 when fv > th → ">"
        # XGBoost (<):  bit=1 when fv >= th → ">="
        cmp_op = ">=" if self.use_strict_lt else ">"

        return "\n".join(
            [
                "/**",
                " * Single sample prediction (oblivious scalar LUT lookup).",
                " * Thread-safe.",
                " */",
                f"inline {ft} predict(const {ft}* features, size_t n_features) {{",
                "    (void)n_features;",
                f"    {ft} sum = static_cast<{ft}>({init_val});",
                "    for (int t = 0; t < N_TREES; t++) {",
                "        int idx = 0;",
                "        for (int d = 0; d < DEPTH; d++)",
                f"            idx |= (features[fi[t * DEPTH + d]] {cmp_op} th[t * DEPTH + d]) << d;",
                "        sum += lv[t * N_LEAVES + idx];",
                "    }",
                "    return sum;",
                "}",
            ]
        )
