"""Per-tree hybrid oblivious + traversal C++ generator.

DESIGN BACKGROUND:
    Auto selection can choose LUT representation per tree: trees with
    1 <= k_t <= k_cap are grouped by k and lowered to oblivious LUT code,
    while trees above the cap (or k=0) stay as branch-free traversal code.
    This avoids the global padding to the forest-wide max k that would
    otherwise inflate LUT memory for models with wide k spans (e.g.
    LightGBM k in 1..32).

DESIGN RATIONALE:
    Reuse existing generators per group as embedded sub-namespaces:
    - ObliviousSimdGenerator for 8-tree AVX2 groups when AVX2 is present,
      else ObliviousScalarGenerator.
    - CPPGenerator(method="branch_free") for the remaining trees.
    A thin wrapper adds base_score once and sums all sub-namespace predicts.
    Sub-generators are constructed with base_score=0.0 to avoid double
    counting.  ``feature_mode="blend_regroup"`` forwards feature-affinity
    regrouping to each per-k SIMD sub-namespace.

EVIDENCE:
    LightGBM breast_cancer 437 trees: k<=12 selects 310 trees (66,576 B) and
    127 traversal trees; generated header prediction max error checked in
    tests/test_auto_selection.py against the Python model.

DEPENDENCIES:
    loguru, core auto_plan/generator/tree and sibling generator classes.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from ..core.auto_plan import plan_auto_from_trees
from ..core.generator import BatchPredictConfig, Generator
from ..core.tree import TreeData, _fmt_float
from .cpp_generator import CPPGenerator
from .oblivious_scalar_generator import ObliviousScalarGenerator
from .oblivious_simd_generator import ObliviousSimdGenerator


class ObliviousHybridGenerator(Generator):
    """Generate a header mixing LUT groups and branch-free traversal trees.

    DESIGN: Groups selected trees by exact k so each LUT group has a uniform
    depth; remaining trees use CPPGenerator branch_free traversal.
    THREAD SAFETY: Generator instance is stateless between generate calls;
    emitted headers expose thread-safe predict functions.
    PERFORMANCE: LUT bytes follow sum(2^k_t * float_bytes) without padding
    to the forest-wide max k.
    EXAMPLE:
        >>> ObliviousHybridGenerator(namespace="ml").generate(trees, path)
    """

    def __init__(
        self,
        *,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        max_k: int = 20,
        k_cap_max: int = 12,
        memory_budget_bytes: int | None = None,
        supports_avx2: bool | None = None,
        supports_avx512: bool | None = None,
        accum_double: bool = False,
        feature_mode: str = "gather",
        simd_isa: str = "avx2",
        merge_identical: bool = True,
    ) -> None:
        if feature_mode not in ("gather", "blend", "blend_regroup"):
            raise ValueError(
                f"Invalid feature_mode: '{feature_mode}'. "
                "Expected 'gather', 'blend' or 'blend_regroup'"
            )
        if simd_isa not in ("avx2", "avx512"):
            raise ValueError(
                f"Invalid simd_isa: '{simd_isa}'. Expected 'avx2' or 'avx512'"
            )
        self.feature_mode = feature_mode
        self.simd_isa = simd_isa
        self.namespace = namespace
        self.float_type = float_type
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt
        self.max_k = max_k
        self.k_cap_max = k_cap_max
        self.memory_budget_bytes = memory_budget_bytes
        if simd_isa == "avx512" and float_type != "float":
            raise ValueError("simd_isa='avx512' requires float_type='float'")
        if simd_isa == "avx512":
            if supports_avx2 is False or supports_avx512 is False:
                raise ValueError(
                    "simd_isa='avx512' requires supports_avx2=True and "
                    "supports_avx512=True"
                )
            if supports_avx512 is None:
                supports_avx512 = True
            if supports_avx2 is None:
                supports_avx2 = True
        elif supports_avx512 is True:
            raise ValueError(
                "simd_isa='avx2' conflicts with supports_avx512=True; "
                "pass simd_isa='avx512' for 16-lane generation"
            )
        self.supports_avx2 = supports_avx2
        self.supports_avx512 = supports_avx512
        self.accum_double = accum_double
        self.merge_identical = merge_identical

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        content = self._build_header(trees)
        self._write_file(content, output_path)
        logger.info("Generated hybrid oblivious C++ header: {}", output_path)

    def _sub_prefix(self, kind: str) -> str:
        if self.namespace:
            return f"{self.namespace}::_tm2c_{kind}"
        return f"_tm2c_{kind}"

    @staticmethod
    def _strip_preamble(text: str) -> str:
        lines = [
            line
            for line in text.splitlines()
            if not line.startswith("#pragma once") and not line.startswith("#include")
        ]
        return "\n".join(lines).strip()

    def _build_header(self, trees: list[TreeData]) -> str:
        plan = plan_auto_from_trees(
            trees,
            float_type=self.float_type,
            memory_budget_bytes=self.memory_budget_bytes,
            supports_avx2=self.supports_avx2,
            supports_avx512=self.supports_avx512,
            max_k=self.max_k,
            k_cap_max=self.k_cap_max,
        )

        groups: dict[int, list[TreeData]] = {}
        for idx in plan.lut_tree_indices:
            tree = trees[idx]
            k = plan.k_values[idx]
            groups.setdefault(k, []).append(tree)
        traversal = [trees[i] for i in plan.traversal_tree_indices]

        ft = self.float_type
        sfx = "f" if ft == "float" else ""
        use_simd = plan.simd_enabled and bool(groups)

        lines: list[str] = [
            "#pragma once",
            "#include <array>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <vector>",
        ]
        if use_simd:
            lines.append("#include <immintrin.h>")
        lines.append("")

        calls: list[tuple[str, str]] = []

        for k in sorted(groups):
            group_trees = groups[k]
            sub_ns = self._sub_prefix(f"lut_k{k}")
            if use_simd:
                sub_gen: ObliviousSimdGenerator | ObliviousScalarGenerator = (
                    ObliviousSimdGenerator(
                        namespace=sub_ns,
                        float_type=ft,
                        max_k=self.max_k,
                        base_score=0.0,
                        use_strict_lt=self.use_strict_lt,
                        accum_double=self.accum_double,
                        feature_mode=self.feature_mode,
                        simd_isa=self.simd_isa,
                        merge_identical=self.merge_identical,
                    )
                )
            else:
                sub_gen = ObliviousScalarGenerator(
                    namespace=sub_ns,
                    float_type=ft,
                    max_k=self.max_k,
                    base_score=0.0,
                    use_strict_lt=self.use_strict_lt,
                    accum_double=self.accum_double,
                    merge_identical=self.merge_identical,
                )
            sub_header = sub_gen._build_header(group_trees)
            lines.append(self._strip_preamble(sub_header))
            lines.append("")
            calls.append((f"_tm2c_lut_k{k}", f"{len(group_trees)} LUT trees k={k}"))

        if traversal:
            sub_ns = self._sub_prefix("traversal")
            trav_gen = CPPGenerator(
                namespace=sub_ns,
                float_type=ft,
                method="branch_free",
                group_size=None,
                base_score=0.0,
                accum_double=self.accum_double,
            )
            trav_header = trav_gen._build_header(traversal)
            lines.append(self._strip_preamble(trav_header))
            lines.append("")
            calls.append(
                ("_tm2c_traversal", f"{len(traversal)} branch-free traversal trees")
            )

        init_val = _fmt_float(self.base_score, sfx)
        rt = "double" if self.accum_double else ft
        if self.accum_double:
            init_val = f"static_cast<double>({init_val})"
        else:
            init_val = f"static_cast<{ft}>({init_val})"
        if self.namespace:
            lines.append(f"namespace {self.namespace} {{")
            lines.append("")

        lines.extend(
            [
                f"static constexpr int N_TREES = {len(trees)};",
                f"static constexpr int N_LUT_TREES = {len(plan.lut_tree_indices)};",
                f"static constexpr int N_TRAVERSAL_TREES = {len(traversal)};",
                "",
                "/**",
                " * Single sample prediction (per-tree hybrid LUT + traversal).",
                " * Thread-safe.",
                " */",
                f"inline {rt} predict(const {ft}* features, size_t n_features) {{",
                "    (void)n_features;",
                f"    {rt} pv = {init_val};",
            ]
        )
        for sub_name, comment in calls:
            lines.append(
                f"    pv += {sub_name}::predict(features, n_features);  // {comment}"
            )
        lines.extend(
            [
                "    return pv;",
                "}",
                "",
                "/**",
                " * Single sample prediction (vector overload).",
                " */",
                f"inline {rt} predict(const std::vector<{ft}>& features) {{",
                "    return predict(features.data(), features.size());",
                "}",
                "",
                "/**",
                " * Single sample prediction (array overload).",
                " */",
                "template <size_t N>",
                f"inline {rt} predict(const std::array<{ft}, N>& features) {{",
                "    return predict(features.data(), N);",
                "}",
                "",
            ]
        )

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

        if self.namespace:
            lines.append("}  // namespace " + self.namespace)

        return "\n".join(lines)


__all__ = ["ObliviousHybridGenerator"]
