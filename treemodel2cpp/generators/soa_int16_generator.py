"""SoA V7: int16 Threshold Quantization.

Quantize float32 thresholds and feature values to int16 for:
1. Integer comparison (1 cycle) vs float comparison (3-4 cycles)
2. 2x data bandwidth reduction (int16 vs float32)
3. 2x SIMD lane width (16 lanes with int16 vs 8 lanes with float32)

Quantization: int16_val = (int16_t)(float_val * scale)
where scale is chosen to maximize precision while avoiding overflow.
Using scale = 10000 gives range [-3.2768, 3.2767] with 0.0001 resolution.

At runtime: fv_int16 = (int16_t)(fv[fi] * scale), then compare with _mm256_cmpgt_epi16.
This requires converting feature values at runtime (1 mul + 1 cvt per feature).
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


# Quantize scale for int16
# range = [-32768, 32767], scale = 10000 → resolution = 0.0001
QUANT_SCALE = 10000


def _qi16(v: float) -> int:
    """Quantize float to int16."""
    val = int(round(v * QUANT_SCALE))
    return max(-32768, min(32767, val))


class SoaInt16Generator(Generator):
    """SoA with int16 threshold quantization."""

    def __init__(
        self,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
    ):
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        ds_trees = [tree_to_ds(t) for t in trees]
        n_trees = len(ds_trees)
        max_depth = max(ds.max_depth for ds in ds_trees) if ds_trees else 0
        n_leaves = 1 << max_depth

        if max_depth > 12:
            raise ValueError(f"max_depth={max_depth} exceeds limit (12).")

        max_feat_id = max((fi for ds in ds_trees for fi in ds.feat_ids), default=0)
        if max_feat_id <= 255:
            fi_type = "uint8_t"
        elif max_feat_id <= 65535:
            fi_type = "uint16_t"
        else:
            fi_type = "uint32_t"

        lines = self._generate_header(ds_trees, n_trees, max_depth, n_leaves, fi_type)
        self._write_file("\n".join(lines), output_path)

    def _generate_header(
        self,
        ds_trees: list[DSTreeData],
        n_trees: int,
        max_depth: int,
        n_leaves: int,
        fi_type: str,
    ) -> list[str]:
        ft = self.float_type
        sfx = "f" if ft == "float" else ""
        # For int16: strict_lt uses > (fv > th), default uses >= (fv >= th)
        # But int16 comparison is: fv_quant > th_quant means fv > th (since quant is monotonic)
        # strict_lt: fv < th → fv_quant < th_quant → NOT(fv_quant >= th_quant)
        # default: fv <= th → fv_quant <= th_quant → NOT(fv_quant > th_quant)
        # We use: gr = (fv > th) ? 1 : 0 for default mode
        #         gr = (fv >= th) ? 1 : 0 for strict_lt mode
        # In int16: _mm256_cmpgt_epi16(fv_q, th_q) gives mask where fv > th

        lines: list[str] = [
            "#pragma once",
            "#include <array>",
            "#include <cstdint>",
            "#include <immintrin.h>",
            "#include <vector>",
            "",
            f"namespace {self.namespace} {{",
            "",
            f"constexpr int N_TREES = {n_trees};",
            f"constexpr int MAX_DEPTH = {max_depth};",
            f"constexpr int N_LEAVES = {n_leaves};",
            f"constexpr int QUANT_SCALE = {QUANT_SCALE};",
            "",
        ]

        # Generate depth-major data arrays — fi (same) + th as int16
        for d in range(max_depth):
            n_nodes_per_tree = 1 << d
            total_nodes = n_trees * n_nodes_per_tree

            fi_d: list[int] = []
            th_d: list[int] = []  # int16 quantized thresholds
            for ds in ds_trees:
                for node_offset in range(n_nodes_per_tree):
                    base_node = (1 << d) - 1
                    node_idx = base_node + node_offset
                    if node_idx < len(ds.feat_ids):
                        fi_d.append(ds.feat_ids[node_idx])
                        th_d.append(_qi16(ds.thresholds[node_idx]))
                    else:
                        fi_d.append(0)
                        th_d.append(0)

            lines.append(
                f"alignas(64) static const {fi_type} fi_d{d}[{total_nodes}] = {{"
            )
            for i in range(0, len(fi_d), 20):
                chunk = ", ".join(str(v) for v in fi_d[i : i + 20])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")

            # int16 thresholds
            lines.append(
                f"alignas(64) static const int16_t th_d{d}[{total_nodes}] = {{"
            )
            for i in range(0, len(th_d), 20):
                chunk = ", ".join(str(v) for v in th_d[i : i + 20])
                lines.append(f"    {chunk},")
            lines.append("};")
            lines.append("")

        # Leaf values (still float)
        lv_flat: list[float] = []
        for ds in ds_trees:
            if ds.max_depth < max_depth:
                fanout = 1 << (max_depth - ds.max_depth)
                for lv_val in ds.leaf_values:
                    lv_flat.extend([lv_val] * fanout)
            else:
                lv_flat.extend(ds.leaf_values)

        lines.append(f"alignas(64) static const {ft} lv[{n_trees * n_leaves}] = {{")
        for i in range(0, len(lv_flat), 10):
            chunk = ", ".join(_ff(v) for v in lv_flat[i : i + 10])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

        # === Predict function ===
        lines.append("/**")
        lines.append(
            " * Single sample prediction (SoA V7: int16 threshold quantization)."
        )
        lines.append(
            f" * Quantization scale: {QUANT_SCALE} (resolution: {1.0 / QUANT_SCALE:.4f})"
        )
        lines.append(" */")
        lines.append(f"inline {ft} predict(const {ft}* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        lines.append(f"    alignas(32) int32_t nodes[{n_trees}];")
        lines.append("")

        # === Depth 0 ===
        # For each group of 8 trees, convert fv[fi] to int16, compare with int16 threshold
        lines.append("    // Depth 0: int16 quantized comparison")
        lines.append("    {")
        lines.append("        int t = 0;")
        lines.append("        for (; t + 7 < N_TREES; t += 8) {")
        # Quantize 8 feature values to int16
        # We use _mm256_set_epi32 to load as int32, then pack to int16
        # Actually simpler: load as float, multiply by scale, convert to int32, then pack
        lines.append("            __m256 fvals = _mm256_set_ps(")
        lines.append(
            "                fv[fi_d0[t+7]], fv[fi_d0[t+6]], fv[fi_d0[t+5]], fv[fi_d0[t+4]],"
        )
        lines.append(
            "                fv[fi_d0[t+3]], fv[fi_d0[t+2]], fv[fi_d0[t+1]], fv[fi_d0[t+0]]);"
        )
        lines.append(
            "            __m256 fv_q = _mm256_cvtepi32_ps(_mm256_cvttps_epi32("
        )
        lines.append(
            "                _mm256_mul_ps(fvals, _mm256_set1_ps((float)QUANT_SCALE))));"
        )
        lines.append("            __m256i fv_qi = _mm256_cvttps_epi32(")
        lines.append(
            "                _mm256_mul_ps(fvals, _mm256_set1_ps((float)QUANT_SCALE)));"
        )
        # Load int16 thresholds — need to expand to int32 for comparison
        # th_d0 is int16[], so load 128 bits (8 int16) and sign-extend to 256 bits (8 int32)
        lines.append(
            "            __m128i th16 = _mm_load_si128((const __m128i*)&th_d0[t]);"
        )
        lines.append("            __m256i th_qi = _mm256_cvtepi16_epi32(th16);")
        # Compare: fv_qi > th_qi → right (gr=1), else left (gr=0)
        if self.use_strict_lt:
            # strict_lt: gr = (fv >= th) ? 1 : 0 → NOT(fv < th) → fv >= th
            # In int: fv_qi >= th_qi → use _mm256_cmpgt_epi32 + _mm256_cmpeq_epi32
            # Simpler: use NOT(fv_qi < th_qi) = NOT(_mm256_cmpgt_epi32(th_qi, fv_qi))
            lines.append(
                "            __m256i cmp = _mm256_xor_si256(_mm256_cmpgt_epi32(th_qi, fv_qi), _mm256_set1_epi32(-1));"
            )
        else:
            # default: gr = (fv > th) ? 1 : 0
            lines.append("            __m256i cmp = _mm256_cmpgt_epi32(fv_qi, th_qi);")
        lines.append(
            "            __m256i gr = _mm256_and_si256(cmp, _mm256_set1_epi32(1));"
        )
        lines.append(
            "            _mm256_store_si256((__m256i*)(nodes+t), _mm256_add_epi32(_mm256_set1_epi32(1), gr));"
        )
        lines.append("        }")
        # Scalar tail
        lines.append("        for (; t < N_TREES; t++) {")
        lines.append(
            "            int16_t fv_q = (int16_t)(fv[fi_d0[t]] * QUANT_SCALE);"
        )
        if self.use_strict_lt:
            lines.append("            int gr = (fv_q >= th_d0[t]) ? 1 : 0;")
        else:
            lines.append("            int gr = (fv_q > th_d0[t]) ? 1 : 0;")
        lines.append("            nodes[t] = 1 + gr;")
        lines.append("        }")
        lines.append("    }")
        lines.append("")

        # === Depth 1+ ===
        for d in range(1, max_depth):
            node_base = (1 << d) - 1
            npt = 1 << d

            lines.append(f"    // Depth {d}")
            lines.append("    {")
            lines.append("        int t = 0;")
            lines.append("        for (; t + 7 < N_TREES; t += 8) {")

            for i in range(8):
                lines.append(
                    f"            int off{i} = (t+{i})*{npt} + (nodes[t+{i}] - {node_base});"
                )

            lines.append("")
            lines.append("            __m256 fvals = _mm256_set_ps(")
            lines.append(
                f"                fv[fi_d{d}[off7]], fv[fi_d{d}[off6]], fv[fi_d{d}[off5]], fv[fi_d{d}[off4]],"
            )
            lines.append(
                f"                fv[fi_d{d}[off3]], fv[fi_d{d}[off2]], fv[fi_d{d}[off1]], fv[fi_d{d}[off0]]);"
            )
            # Quantize
            lines.append(
                "            __m256i fv_qi = _mm256_cvttps_epi32(_mm256_mul_ps(fvals, _mm256_set1_ps((float)QUANT_SCALE)));"
            )
            # Load int16 thresholds — but they're scattered (different offsets)
            # Need to gather 8 int16 values from scattered offsets
            # Unfortunately we can't use _mm256_i32gather_epi32 on int16 arrays
            # Use scalar loads and pack
            lines.append("            __m256i th_qi = _mm256_set_epi32(")
            lines.append(
                f"                (int32_t)th_d{d}[off7], (int32_t)th_d{d}[off6], (int32_t)th_d{d}[off5], (int32_t)th_d{d}[off4],"
            )
            lines.append(
                f"                (int32_t)th_d{d}[off3], (int32_t)th_d{d}[off2], (int32_t)th_d{d}[off1], (int32_t)th_d{d}[off0]);"
            )
            # Compare
            if self.use_strict_lt:
                lines.append(
                    "            __m256i cmp = _mm256_xor_si256(_mm256_cmpgt_epi32(th_qi, fv_qi), _mm256_set1_epi32(-1));"
                )
            else:
                lines.append(
                    "            __m256i cmp = _mm256_cmpgt_epi32(fv_qi, th_qi);"
                )
            lines.append(
                "            __m256i gr = _mm256_and_si256(cmp, _mm256_set1_epi32(1));"
            )
            lines.append(
                "            __m256i nd = _mm256_load_si256((__m256i*)(nodes+t));"
            )
            lines.append(
                "            nd = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(nd, 1), _mm256_set1_epi32(1)), gr);"
            )
            lines.append("            _mm256_store_si256((__m256i*)(nodes+t), nd);")
            lines.append("        }")
            # Scalar tail
            lines.append("        for (; t < N_TREES; t++) {")
            lines.append(f"            int off = t*{npt} + (nodes[t] - {node_base});")
            lines.append(
                f"            int16_t fv_q = (int16_t)(fv[fi_d{d}[off]] * QUANT_SCALE);"
            )
            if self.use_strict_lt:
                lines.append(f"            int gr = (fv_q >= th_d{d}[off]) ? 1 : 0;")
            else:
                lines.append(f"            int gr = (fv_q > th_d{d}[off]) ? 1 : 0;")
            lines.append("            nodes[t] = 2*nodes[t] + 1 + gr;")
            lines.append("        }")
            lines.append("    }")
            lines.append("")

        # Leaf sum (float)
        init_val = _ff(self.base_score) if self.base_score != 0.0 else f"0.0{sfx}"
        lines.append(f"    {ft} sum = {init_val};")
        lines.append("    for (int t = 0; t < N_TREES; t++)")
        lines.append("        sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];")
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
