"""Layer-condition deduplicated SoA C++ generator.

DESIGN BACKGROUND:
    E2/E3 experiments showed that for symmetric or near-symmetric forests
    (notably CatBoost) every tree-layer can be broadcast when all nodes at
    the same depth share one ``(feature, threshold)`` pair, while
    non-symmetric trees keep per-tree unique condition tables with per-node
    condition ids.  On CatBoost 500 trees depth=6 this reduced p50 latency
    from 3.15 ns/tree (``oblivious_simd``) to 2.52 ns/tree and read-only data
    from 151,872 B to 143,308 B.

DESIGN RATIONALE:
    Depth-major representation like ``SoaNoPadGenerator``:
    - all trees in a layer have ``d_i == 1``: emit one feature array and one
      threshold array per tree; compare 8 trees at a time with AVX2.
    - otherwise: deduplicate the conditions of each tree-layer into
      ``cond_f`` / ``cond_th`` and index them through ``cid`` per heap node.
    Optional ``feature_mode="blend"`` pre-broadcasts the feature vector into
    8-lane vectors and selects each lane's feature with ``_mm256_blendv_ps``
    for broadcast layers (same supply as E1 blend), instead of scalar
    feature loads in ``_mm256_setr_ps``.  The default remains ``"gather"``
    (scalar feature loads for broadcast layers) because the blend variant
    only won on some models.
    This generator is float32/AVX2 only, matching SoaNoPad and auto guardrails
    (``max_depth <= 12``).

EVIDENCE:
    E3 (2026-12-24, breast_cancer, CatBoost/XGBoost): CatBoost
    ``soa_dedup`` 2.524 ns/tree p50 / 143,308 B rodata / max_abs_err
    9.95e-6; XGBoost ``soa_dedup`` 8.014 ns/tree vs ``soa`` 6.012 so the
    build-time benchmark keeps branch_free.  LightGBM fails the dedup
    eligibility gate (depth 15 > 12, fill_rate 0.0003).

DEPENDENCIES:
    Standard library and numpy-free generator helpers; ``core.tree`` and
    ``core.ds_tree``.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..core.ds_tree import DSTreeData, tree_to_ds
from ..core.generator import BatchPredictConfig, Generator
from ..core.tree import TreeData, _fmt_threshold
from .soa_dedup_layout import flatten_leaf_values


def _ff(v: float) -> str:
    if v == 0.0:
        return "0.0f"
    text = f"{v:.8g}"
    if (
        "." not in text
        and "e" not in text
        and "E" not in text
        and "inf" not in text
        and "nan" not in text
    ):
        text += ".0"
    return f"{text}f"


class SoaDedupGenerator(Generator):
    """Generate layer-condition deduplicated depth-major SoA C++ code."""

    def __init__(
        self,
        *,
        namespace: str | None = None,
        float_type: str = "float",
        base_score: float = 0.0,
        use_strict_lt: bool = False,
        accum_double: bool = False,
        feature_mode: str = "gather",
    ) -> None:
        if float_type != "float":
            raise ValueError(
                "SoaDedupGenerator requires float_type='float' "
                "(AVX2 32-bit lanes); use method='branch_free' or 'soa' "
                "with float_type='double'"
            )
        if feature_mode not in ("gather", "blend"):
            raise ValueError(
                f"Invalid feature_mode: '{feature_mode}'. Expected 'gather' or 'blend'"
            )
        self.namespace = namespace or "ml"
        self.float_type = float_type
        self.base_score = base_score
        self.use_strict_lt = use_strict_lt
        self.accum_double = accum_double
        self.feature_mode = feature_mode
        self.predict_type = "double" if accum_double else float_type

    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        if not trees:
            raise ValueError("No trees found in model")
        ds_trees = [tree_to_ds(tree) for tree in trees]
        max_depth = max(ds.max_depth for ds in ds_trees)
        if max_depth > 12:
            raise ValueError(f"max_depth={max_depth} exceeds limit (12).")
        content = self._build_header(ds_trees, max_depth)
        self._write_file(content, output_path)

    def _build_header(
        self,
        ds_trees: list[DSTreeData],
        max_depth: int,
    ) -> str:
        n_trees = len(ds_trees)
        n_leaves = 1 << max_depth
        max_feat = max(
            (fi for ds in ds_trees for fi in ds.feat_ids),
            default=0,
        )
        fi_type = (
            "uint8_t"
            if max_feat <= 255
            else ("uint16_t" if max_feat <= 65535 else "uint32_t")
        )
        cmp_pred = "_CMP_GE_OS" if self.use_strict_lt else "_CMP_GT_OS"
        scalar_cmp = ">=" if self.use_strict_lt else ">"
        ft = "float"
        rt = self.predict_type

        lines: list[str] = [
            "#pragma once",
            "#include <array>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <immintrin.h>",
            "#include <vector>",
            "",
            f"namespace {self.namespace} {{",
            "",
            f"constexpr int N_TREES = {n_trees};",
            f"constexpr int MAX_DEPTH = {max_depth};",
            f"constexpr int N_LEAVES = {n_leaves};",
            "",
        ]

        layer_info: list[dict] = []
        for d in range(max_depth):
            npt = 1 << d
            node_base = (1 << d) - 1
            ds_conds: list[list[tuple[int, float]]] = []
            for ds in ds_trees:
                conds: list[tuple[int, float]] = []
                for off in range(npt):
                    ni = node_base + off
                    if ni < len(ds.feat_ids):
                        conds.append((ds.feat_ids[ni], ds.thresholds[ni]))
                    else:
                        conds.append((0, 0.0))
                ds_conds.append(conds)
            unique_counts = [len(set(conds)) for conds in ds_conds]
            all_bc = all(count == 1 for count in unique_counts)
            layer_info.append(
                {
                    "d": d,
                    "d_i_hist": dict(sorted(Counter(unique_counts).items())),
                    "all_bc": all_bc,
                }
            )
            if all_bc:
                bcf = [conds[0][0] for conds in ds_conds]
                bct = [conds[0][1] for conds in ds_conds]
                lines.append(
                    f"static const {fi_type} bc_f_d{d}[{n_trees}] = "
                    f"{{{', '.join(map(str, bcf))}}};"
                )
                lines.append(
                    f"alignas(32) static const float bc_th_d{d}[{n_trees}] = "
                    "{"
                    + ", ".join(_fmt_threshold(v, self.use_strict_lt, ft) for v in bct)
                    + "};"
                )
            else:
                cond_f: list[int] = []
                cond_th: list[float] = []
                cond_off: list[int] = [0]
                cids: list[int] = []
                max_c = 1
                for conds in ds_conds:
                    uniq = list(dict.fromkeys(conds))
                    max_c = max(max_c, len(uniq))
                    idx = {c: i for i, c in enumerate(uniq)}
                    for fi, threshold in uniq:
                        cond_f.append(fi)
                        cond_th.append(threshold)
                    cond_off.append(len(cond_f))
                    for cond in conds:
                        cids.append(idx[cond])
                cid_type = "uint8_t" if max_c <= 256 else "uint16_t"
                lines.append(
                    f"static const {fi_type} cond_f_d{d}[{len(cond_f)}] = "
                    f"{{{', '.join(map(str, cond_f))}}};"
                )
                lines.append(
                    f"static const float cond_th_d{d}[{len(cond_th)}] = "
                    "{"
                    + ", ".join(
                        _fmt_threshold(v, self.use_strict_lt, ft) for v in cond_th
                    )
                    + "};"
                )
                lines.append(
                    f"static const int32_t cond_off_d{d}[{len(cond_off)}] = "
                    f"{{{', '.join(map(str, cond_off))}}};"
                )
                lines.append(
                    f"static const {cid_type} cid_d{d}[{len(cids)}] = "
                    f"{{{', '.join(map(str, cids))}}};"
                )
            lines.append("")

        lv_flat = flatten_leaf_values(ds_trees, max_depth)
        lines.append(
            f"alignas(32) static const float lv[{n_trees * n_leaves}] = "
            f"{{{', '.join(_ff(v) for v in lv_flat)}}};"
        )
        lines.append("")

        init_val = _ff(self.base_score) if self.base_score != 0.0 else "0.0f"
        if self.accum_double:
            init_val = f"static_cast<double>({init_val})"
        lines.append("/** Single sample prediction (layer-dedup SoA, depth-major). */")
        lines.append(f"inline {rt} predict(const float* fv, size_t n_features) {{")
        lines.append("    (void)n_features;")
        if self.feature_mode == "blend":
            lines.append(f"    alignas(32) float bcast[({max_feat + 1}) * 8];")
            lines.append(
                f"    for (int f = 0; f < {max_feat + 1}; ++f) "
                "_mm256_store_ps(bcast + f * 8, _mm256_set1_ps(fv[f]));"
            )
        lines.append("    alignas(32) int32_t nodes[N_TREES] = {};")

        for d in range(max_depth):
            npt = 1 << d
            node_base = (1 << d) - 1
            info = layer_info[d]
            lines.append(f"    // Depth {d}: d_i={info['d_i_hist']}")
            lines.append("    {")
            lines.append("        int t = 0;")
            if info["all_bc"]:
                if self.feature_mode == "blend":
                    bcf = [
                        ds.feat_ids[node_base] if node_base < len(ds.feat_ids) else 0
                        for ds in ds_trees
                    ]
                    # Emit per-8-tree groups with compile-time blend masks.
                    for g in range(n_trees // 8):
                        t = g * 8
                        fids = bcf[t : t + 8]
                        distinct: list[int] = []
                        for f in fids:
                            if f not in distinct:
                                distinct.append(f)
                        lines.append("        {")
                        lines.append(
                            "            __m256 fvals = "
                            f"_mm256_load_ps(bcast + {distinct[0]} * 8);"
                        )
                        for f in distinct[1:]:
                            mask = [-1 if fid == f else 0 for fid in fids]
                            ms = ", ".join(map(str, mask))
                            lines.append("            {")
                            lines.append(
                                "                __m256 m = "
                                "_mm256_castsi256_ps("
                                f"_mm256_setr_epi32({ms}));"
                            )
                            lines.append(
                                "                fvals = _mm256_blendv_ps("
                                "fvals, "
                                f"_mm256_load_ps(bcast + {f} * 8), m);"
                            )
                            lines.append("            }")
                        lines.append(
                            f"            __m256 ths = "
                            f"_mm256_load_ps(&bc_th_d{d}[{t}]);"
                        )
                        lines.append(
                            "            __m256 cmp = "
                            f"_mm256_cmp_ps(fvals, ths, {cmp_pred});"
                        )
                        lines.append(
                            "            __m256i gr = _mm256_and_si256("
                            "_mm256_castps_si256(cmp), "
                            "_mm256_set1_epi32(1));"
                        )
                        if d == 0:
                            lines.append(
                                "            _mm256_store_si256("
                                f"(__m256i*)(nodes + {t}), "
                                "_mm256_add_epi32(_mm256_set1_epi32(1), gr));"
                            )
                        else:
                            lines.append(
                                "            __m256i nd = _mm256_load_si256("
                                f"(__m256i*)(nodes + {t}));"
                            )
                            lines.append(
                                "            nd = _mm256_add_epi32("
                                "_mm256_add_epi32("
                                "_mm256_slli_epi32(nd, 1), "
                                "_mm256_set1_epi32(1)), gr);"
                            )
                            lines.append(
                                "            _mm256_store_si256("
                                f"(__m256i*)(nodes + {t}), nd);"
                            )
                        lines.append("        }")
                    lines.append(
                        f"        for (t = {(n_trees // 8) * 8}; t < N_TREES; t++) {{"
                    )
                    if d == 0:
                        lines.append(
                            f"            int gr = (fv[bc_f_d{d}[t]] "
                            f"{scalar_cmp} bc_th_d{d}[t]) ? 1 : 0;"
                        )
                        lines.append("            nodes[t] = 1 + gr;")
                    else:
                        lines.append(
                            f"            int gr = (fv[bc_f_d{d}[t]] "
                            f"{scalar_cmp} bc_th_d{d}[t]) ? 1 : 0;"
                        )
                        lines.append("            nodes[t] = 2 * nodes[t] + 1 + gr;")
                    lines.append("        }")
                else:
                    lines.append("        for (; t + 7 < N_TREES; t += 8) {")
                    lines.append(
                        "            __m256 fvals = _mm256_setr_ps("
                        + ", ".join(f"fv[bc_f_d{d}[t+{i}]]" for i in range(8))
                        + ");"
                    )
                    lines.append(
                        f"            __m256 ths = _mm256_load_ps(&bc_th_d{d}[t]);"
                    )
                    lines.append(
                        f"            __m256 cmp = _mm256_cmp_ps(fvals, ths, {cmp_pred});"
                    )
                    lines.append(
                        "            __m256i gr = _mm256_and_si256("
                        "_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                    )
                    if d == 0:
                        lines.append(
                            "            _mm256_store_si256("
                            "(__m256i*)(nodes + t), "
                            "_mm256_add_epi32(_mm256_set1_epi32(1), gr));"
                        )
                    else:
                        lines.append(
                            "            __m256i nd = _mm256_load_si256("
                            "(__m256i*)(nodes + t));"
                        )
                        lines.append(
                            "            nd = _mm256_add_epi32("
                            "_mm256_add_epi32(_mm256_slli_epi32(nd, 1), "
                            "_mm256_set1_epi32(1)), gr);"
                        )
                        lines.append(
                            "            _mm256_store_si256((__m256i*)(nodes + t), nd);"
                        )
                    lines.append("        }")
                    lines.append("        for (; t < N_TREES; t++) {")
                    if d == 0:
                        lines.append(
                            f"            int gr = (fv[bc_f_d{d}[t]] "
                            f"{scalar_cmp} bc_th_d{d}[t]) ? 1 : 0;"
                        )
                        lines.append("            nodes[t] = 1 + gr;")
                    else:
                        lines.append(
                            f"            int gr = (fv[bc_f_d{d}[t]] "
                            f"{scalar_cmp} bc_th_d{d}[t]) ? 1 : 0;"
                        )
                        lines.append("            nodes[t] = 2 * nodes[t] + 1 + gr;")
                    lines.append("        }")
            else:
                lines.append("        for (; t + 7 < N_TREES; t += 8) {")
                for i in range(8):
                    if d == 0:
                        lines.append(f"            int off{i} = (t+{i});")
                    else:
                        lines.append(
                            f"            int off{i} = (t+{i})*{npt} + "
                            f"(nodes[t+{i}] - {node_base});"
                        )
                for i in range(8):
                    lines.append(
                        f"            int ci{i} = "
                        f"cond_off_d{d}[t+{i}] + cid_d{d}[off{i}];"
                    )
                    lines.append(f"            int fi{i} = cond_f_d{d}[ci{i}];")
                    lines.append(f"            float th{i} = cond_th_d{d}[ci{i}];")
                lines.append(
                    "            __m256 fvals = _mm256_setr_ps("
                    + ", ".join(f"fv[fi{i}]" for i in range(8))
                    + ");"
                )
                lines.append(
                    "            __m256 ths = _mm256_setr_ps("
                    + ", ".join(f"th{i}" for i in range(8))
                    + ");"
                )
                lines.append(
                    f"            __m256 cmp = _mm256_cmp_ps(fvals, ths, {cmp_pred});"
                )
                lines.append(
                    "            __m256i gr = _mm256_and_si256("
                    "_mm256_castps_si256(cmp), _mm256_set1_epi32(1));"
                )
                if d == 0:
                    lines.append(
                        "            _mm256_store_si256("
                        "(__m256i*)(nodes + t), "
                        "_mm256_add_epi32(_mm256_set1_epi32(1), gr));"
                    )
                else:
                    lines.append(
                        "            __m256i nd = _mm256_load_si256("
                        "(__m256i*)(nodes + t));"
                    )
                    lines.append(
                        "            nd = _mm256_add_epi32("
                        "_mm256_add_epi32(_mm256_slli_epi32(nd, 1), "
                        "_mm256_set1_epi32(1)), gr);"
                    )
                    lines.append(
                        "            _mm256_store_si256((__m256i*)(nodes + t), nd);"
                    )
                lines.append("        }")
                lines.append("        for (; t < N_TREES; t++) {")
                if d == 0:
                    lines.append("            int off = t;")
                else:
                    lines.append(
                        f"            int off = t*{npt} + (nodes[t] - {node_base});"
                    )
                lines.append(f"            int ci = cond_off_d{d}[t] + cid_d{d}[off];")
                lines.append(
                    f"            int gr = (fv[cond_f_d{d}[ci]] {scalar_cmp} "
                    f"cond_th_d{d}[ci]) ? 1 : 0;"
                )
                if d == 0:
                    lines.append("            nodes[t] = 1 + gr;")
                else:
                    lines.append("            nodes[t] = 2 * nodes[t] + 1 + gr;")
                lines.append("        }")
            lines.append("    }")
            lines.append("")

        lines.append(f"    {rt} sum = {init_val};")
        lines.append("    for (int t = 0; t < N_TREES; t++)")
        if self.accum_double:
            lines.append(
                "        sum += static_cast<double>("
                "lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)]);"
            )
        else:
            lines.append("        sum += lv[t*N_LEAVES + nodes[t] - (N_LEAVES - 1)];")
        lines.append("    return sum;")
        lines.append("}")
        lines.append("")

        lines.append(f"inline {rt} predict(const std::vector<float>& fv) {{")
        lines.append("    return predict(fv.data(), fv.size());")
        lines.append("}")
        lines.append("")
        lines.append("template <size_t N>")
        lines.append(f"inline {rt} predict(const std::array<float, N>& fv) {{")
        lines.append("    return predict(fv.data(), N);")
        lines.append("}")
        lines.append("")
        config = BatchPredictConfig(
            func_name="predict_batch",
            predict_call="predict",
            type_expr="float",
            use_template=False,
            include_vector_overload=True,
            is_static=False,
            has_default_nthreads=True,
            void_nthreads=False,
        )
        lines.append(self._generate_batch_predict(config))
        lines.append("")
        lines.append(f"}}  // namespace {self.namespace}")
        lines.append("")
        return "\n".join(lines)


__all__ = ["SoaDedupGenerator"]
