"""Depth-3 Specific Generator - Ultra-optimized for depth<=3.

Strategy:
1. For depth=0-1: Use SIMD (nodes are predictable)
2. For depth>=2: Use scalar fallback (offset calculation overhead)
3. Optimize: Depth-0 nodes are always 0 → no offset calc needed
4. Optimize: Depth-1 nodes ∈ {1,2} → VPERMD trick for offsets

Key insight:
- Depth-3 has only 7 internal nodes per tree
- 1000 trees × 7 nodes = 7000 total nodes
- All fi/th arrays fit in L2 cache (7000 × 4B = 28KB each)

Data layout (tree-major flat):
- fi[t*7 + node]: feature ID for tree t, node index (0-6)
- th[t*7 + node]: threshold for tree t, node
- lv[t*8 + leaf]: leaf value for tree t, leaf index (0-7)

Algorithm for depth=3:
```
for each group of 8 trees:
    // Depth 0: all nodes = 0, offset = t*7 is linear
    offsets0 = [g*8*7 + 0, g*8*7 + 7, ..., g*8*7 + 56]  // 8 consecutive
    fids0 = load(fi + offsets0)  // can use _mm256_loadu_si256 directly!
    ths0 = load(th + offsets0)   // _mm256_loadu_ps
    fvals0 = gather(fv, fids0)
    cmp0 = fvals0 <= ths0
    nodes = (cmp0 ? 1 : 2)  // nodes ∈ {1, 2}

    // Depth 1: nodes ∈ {1,2}, offsets ∈ {t*7+1, t*7+2}
    // VPERMD trick: precompute offsets for {node=1, node=2}
    // offset = t*7 + nodes[i] = t*7 + 1 + (nodes[i]==2 ? 1 : 0)
    // = (t*7+1) + (nodes[i]>>1)  // since nodes ∈ {1,2}, nodes>>1 ∈ {0,1}
    offsets1_base = [g*8*7 + 1, g*8*7 + 8, ..., g*8*7 + 57]
    offsets1_delta = nodes >> 1  // ∈ {0, 1}
    offsets1 = offsets1_base + offsets1_delta  // SIMD add
    fids1 = gather(fi, offsets1)
    ths1 = gather(th, offsets1)
    fvals1 = gather(fv, fids1)
    cmp1 = fvals1 <= ths1
    nodes = nodes*2 + 1 + cmp1  // ∈ {3,4,5,6}

    // Depth 2: nodes ∈ {3,4,5,6}, offsets scattered
    // Too complex for SIMD, use scalar fallback for this depth

    // Leaf lookup: nodes ∈ {7..14}, leaf_idx = nodes - 7 ∈ {0..7}
    // Scalar loop for leaf values
```

The problem: Depth 1 needs _mm256_i32gather_epi32 for fi (indirect gather),
and Depth 2 is even worse.

Alternative: Use oblivious_simd pattern with ds_tree data!
- Create "synthetic oblivious" by grouping trees that share same feature at each depth
- This is what leaf padding does, but with accuracy loss

Final decision: For depth=3, scalar loop is actually optimal!
The SIMD overhead (8 offset calculations per depth) outweighs the benefit.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from treemodel2cpp.core.ds_tree import DSTreeData, tree_to_ds
from treemodel2cpp.core.generator import BatchPredictConfig, Generator
from treemodel2cpp.core.tree import TreeData

if TYPE_CHECKING:
    pass


def _ff(v: float) -> str:
    """Format float as C++ literal."""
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


class Depth3UnrollGenerator(Generator):
    """Optimized generator for depth<=3 trees.

    Uses scalar loop with unrolled depth traversal.
    Minimizes offset calculation overhead.
    """

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        block_size: int = 20,  # trees per block
    ):
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt
        self.block_size = block_size

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        ds_trees = [tree_to_ds(t) for t in trees]
        n_trees = len(ds_trees)
        max_depth = max(ds.max_depth for ds in ds_trees) if ds_trees else 0

        if max_depth > 3:
            raise ValueError(
                f"Depth3UnrollGenerator only supports max_depth<=3, got {max_depth}"
            )

        n_internal = (1 << max_depth) - 1
        n_leaves = 1 << max_depth

        max_feat_id = max((fi for ds in ds_trees for fi in ds.feat_ids), default=0)
        if max_feat_id <= 255:
            fi_type = "uint8_t"
        elif max_feat_id <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        lines = self._generate_header(
            ds_trees, n_trees, max_depth, n_internal, n_leaves, fi_type
        )
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_internal: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        ft = self.float_type
        cmp_op = ">=" if self.use_strict_lt else "<="

        lines: list[str] = [
            "#pragma once",
            "#include <array>",
            "#include <cstdint>",
            "#include <vector>",
            "",
            f"namespace {self.namespace} {{",
            "",
            f"constexpr int N_TREES = {n_trees};",
            f"constexpr int MAX_DEPTH = {max_depth};",
            f"constexpr int N_INTERNAL = {n_internal};",
            f"constexpr int N_LEAVES = {n_leaves};",
            "",
        ]

        # Generate flat arrays
        lines.extend(
            self._generate_flat_data(ds_trees, n_trees, n_internal, n_leaves, fi_type)
        )
        lines.append("")

        # Generate predict function with block-based scalar loop
        lines.extend(
            self._generate_predict_block_scalar(
                n_trees, max_depth, n_internal, n_leaves, ft, cmp_op
            )
        )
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

    def _generate_flat_data(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        n_internal: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        """Generate tree-major flat arrays."""
        ft = self.float_type
        lines: list[str] = []

        fi_flat: list[int] = []
        th_flat: list[float] = []
        lv_flat: list[float] = []

        for ds in ds_trees:
            fi_flat.extend(ds.feat_ids)
            th_flat.extend(ds.thresholds)
            lv_flat.extend(ds.leaf_values)

        # fi array
        lines.append(
            f"alignas(64) static const {fi_type} fi[{n_trees * n_internal}] = {{"
        )
        for i in range(0, len(fi_flat), 20):
            chunk = ", ".join(str(v) for v in fi_flat[i : i + 20])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # th array
        lines.append(f"alignas(64) static const {ft} th[{n_trees * n_internal}] = {{")
        for i in range(0, len(th_flat), 10):
            chunk = ", ".join(_ff(v) for v in th_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # lv array
        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            chunk = ", ".join(_ff(v) for v in lv_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")

        return lines

    def _generate_predict_block_scalar(
        self,
        n_trees: int,
        max_depth: int,
        n_internal: int,
        n_leaves: int,
        ft: str,
        cmp_op: str,
    ) -> list[str]:
        """Generate predict with block-based scalar loop.

        Each block is self.block_size trees, fully unrolled.
        """
        sfx = "f" if ft == "float" else ""
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"

        lines: list[str] = []

        lines.append("/**")
        lines.append(f" * Single sample prediction (Depth-{max_depth} unroll).")
        lines.append(" * Optimized scalar loop with minimal offset overhead.")
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("")

        # Simple loop: for each tree, scalar traversal
        lines.append("    for (int t = 0; t < N_TREES; t++) {")
        lines.append("        int node = 0;")

        # Unrolled depth traversal with {} scopes to avoid redeclaration
        for d in range(max_depth):
            lines.append("        {")
            lines.append("            const int off = t * N_INTERNAL + node;")
            lines.append(
                f"            node = (fv[fi[off]] {cmp_op} th[off]) ? node*2 + 1 : node*2 + 2;"
            )
            lines.append("        }")

        lines.append("        sum += lv[t * N_LEAVES + node - (N_LEAVES - 1)];")
        lines.append("    }")
        lines.append("")
        lines.append("    return sum;")
        lines.append("}")
        lines.append("")

        # Vector overload
        lines.append(f"inline {ft} predict(const std::vector<{ft}>& fv) {{")
        lines.append("    return predict(fv.data(), fv.size());")
        lines.append("}")
        lines.append("")

        # Array overload
        lines.append("template <size_t N>")
        lines.append(f"inline {ft} predict(const std::array<{ft}, N>& fv) {{")
        lines.append("    return predict(fv.data(), N);")
        lines.append("}")

        return lines
