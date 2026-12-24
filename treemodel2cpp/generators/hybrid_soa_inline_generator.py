"""Hybrid SOA+Inline Generator.

Key idea: Split trees into small chunks (e.g., 16 trees per chunk). Each chunk
generates an inline branch_free function where fi is a compile-time constant,
eliminating double-indirect addressing overhead. Chunk size is controlled to
fit in L1i cache (~5KB per chunk, much smaller than 32KB L1i).

Multiple chunk functions are called sequentially from a main predict loop.
The main loop is simple and data-driven (no L1i thrashing).

Expected benefits:
- Within chunk: fi is compile-time constant, eliminating fv[fi] indirection
- Chunk size small: no L1i thrashing
- Main loop: minimal code footprint

Previous experiments showed:
- branch_free (-Os) for 10 trees ≈ 2.8KB code
- 16 trees per chunk ≈ 4.5KB, well below L1i limit
- branch_free at 100 trees: 3.87 ns/tree (faster than soa's 5.27 at 500+ trees)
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


class HybridSoaInlineGenerator(Generator):
    """Hybrid generator: chunk-level branch_free inlining + SOA-style main loop."""

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        chunk_size: int = 16,  # 16 trees per chunk (~4.5KB code)
        base_score: float = 0.0,
        use_strict_lt: bool = False,
    ):
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.chunk_size = chunk_size
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        ds_trees = [tree_to_ds(t) for t in trees]
        n_trees = len(ds_trees)
        max_depth = max(ds.max_depth for ds in ds_trees) if ds_trees else 0
        n_leaves = 1 << max_depth

        if max_depth > 12:
            raise ValueError(f"max_depth={max_depth} exceeds limit (12).")

        lines = self._generate_header(ds_trees, n_trees, max_depth, n_leaves)
        self._write_file("\n".join(lines), output_path)

    def _generate_chunk_function(
        self,
        chunk_trees: list[DSTreeData],
        chunk_id: int,
        max_depth: int,
    ) -> str:
        """Generate an inline branch_free function for a chunk of trees."""
        ft = self.float_type
        cmp_op = "<" if self.use_strict_lt else "<="

        lines = []
        lines.append(f"inline {ft} chunk_{chunk_id}(const {ft}* fv) {{")
        lines.append(f"    {ft} sum = 0.0f;")

        for ds in chunk_trees:
            # Generate depth traversal with compile-time fi
            # Each node: if fv[fi] < th → go left, else → right
            # Use ternary operator for branch-free

            tree_sum_lines = []

            # Build expression recursively
            def build_node_expr(node_idx: int, depth: int) -> str:
                if depth == max_depth:
                    # Leaf
                    leaf_pos = node_idx - ((1 << max_depth) - 1)
                    if leaf_pos < len(ds.leaf_values):
                        return _ff(ds.leaf_values[leaf_pos])
                    return "0.0f"

                if node_idx >= len(ds.feat_ids):
                    # Pad with leaf value
                    return _ff(ds.leaf_values[0] if ds.leaf_values else 0.0)

                fi = ds.feat_ids[node_idx]
                th = ds.thresholds[node_idx]
                left_expr = build_node_expr(2 * node_idx + 1, depth + 1)
                right_expr = build_node_expr(2 * node_idx + 2, depth + 1)

                return f"(fv[{fi}] {cmp_op} {_ff(th)}) ? ({left_expr}) : ({right_expr})"

            expr = build_node_expr(0, 0)
            tree_sum_lines.append(f"    sum += {expr};")

            lines.extend(tree_sum_lines)

        lines.append("    return sum;")
        lines.append("}")

        return "\n".join(lines)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
    ) -> list[str]:
        ft = self.float_type
        sfx = "f" if ft == "float" else ""
        chunk_size = self.chunk_size

        # Compute number of chunks
        n_chunks = (n_trees + chunk_size - 1) // chunk_size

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
            f"constexpr int N_LEAVES = {n_leaves};",
            f"constexpr int CHUNK_SIZE = {chunk_size};",
            f"constexpr int N_CHUNKS = {n_chunks};",
            "",
        ]

        # Generate chunk functions
        for chunk_id in range(n_chunks):
            start = chunk_id * chunk_size
            end = min(start + chunk_size, n_trees)
            chunk_trees = ds_trees[start:end]

            chunk_fn = self._generate_chunk_function(chunk_trees, chunk_id, max_depth)
            lines.append(chunk_fn)
            lines.append("")

        # Main predict function: calls all chunks sequentially
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"

        lines.append("/**")
        lines.append(" * Single sample prediction (Hybrid SOA+Inline).")
        lines.append(f" * Uses {n_chunks} chunks of {chunk_size} trees each.")
        lines.append(
            " * Each chunk uses branch_free inlining (fi compile-time constant)."
        )
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    {ft} sum = {init_val};")

        # Call all chunks
        for chunk_id in range(n_chunks):
            lines.append(f"    sum += chunk_{chunk_id}(fv);")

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
