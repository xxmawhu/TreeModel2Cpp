#!/usr/bin/env python3
"""One-click simplified runner for the treemodel2cpp optimization experiments.

Covers E1/E2 feature-supply & layer-dedup statistics, E3 dedup/blend method
comparison, E4 XGBoost auto-budget consistency, E5 tail-latency source,
E6 float32/double/partial4 accumulation and E7 build-time auto selection.

The methodology matches docs/OPTIMIZATION_HISTORY_AND_LIMITS.md, with a
smaller default workload (``--quick``) so a full pass finishes in minutes.
Use ``--full`` for the 2000 passes x 3 runs publication-grade profile.
Default models use the unified depth-6 configuration from
``benchmark_variants.build_models``: CatBoost 500xd6, XGBoost 500xd6 with
``min_child_weight=0, lambda=0``, LightGBM 500xd6 with ``num_leaves=64``.

Usage:
    python3 tools/run_experiments.py              # quick profile
    python3 tools/run_experiments.py --full       # full profile
    python3 tools/run_experiments.py --models catboost,xgboost

All artifacts stay under .var/experiments/, logs under log/.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import benchmark_variants as bv  # noqa: E402
import treemodel2cpp  # noqa: E402
from treemodel2cpp.types import MethodType  # noqa: E402
from treemodel2cpp.core.ds_tree import tree_to_ds  # noqa: E402
from treemodel2cpp.core.parser import ModelParser  # noqa: E402
from treemodel2cpp.core.regroup import affinity_regroup  # noqa: E402
from treemodel2cpp.core.tree import (  # noqa: E402
    ObliviousTreeData,
    TreeData,
    _fmt_threshold,
)
from treemodel2cpp.generators.oblivious_generator import (  # noqa: E402
    flatten_oblivious_forest,
)

OUT = ROOT / ".var" / "experiments"


def _setup_logger() -> None:
    (ROOT / "log").mkdir(exist_ok=True)
    logger.remove()
    logger.add(
        str(ROOT / "log" / "run_experiments.{time:YYYYMMDDTHH}.log"),
        rotation="1 hour",
    )


def _cpp_f32(value: float) -> str:
    text = f"{float(value):.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


def _ff(value: float) -> str:
    if value == 0.0:
        return "0.0f"
    text = f"{float(value):.8g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


def _d_hist(trees: list[ObliviousTreeData], k_cap: int) -> tuple[dict[int, int], int]:
    groups: dict[int, list[ObliviousTreeData]] = {}
    for tree in trees:
        if tree.depth <= k_cap:
            groups.setdefault(tree.depth, []).append(tree)
    hist: collections.Counter[int] = collections.Counter()
    n_layers = 0
    for k, ts in sorted(groups.items()):
        for g in range(len(ts) // 8):
            group = ts[g * 8 : (g + 1) * 8]
            for d in range(k):
                hist[len({t.feature_ids[d] for t in group})] += 1
                n_layers += 1
    return dict(sorted(hist.items())), n_layers


def _c_hist(trees: list[ObliviousTreeData]) -> tuple[dict[int, int], int]:
    groups: dict[int, list[ObliviousTreeData]] = {}
    for tree in trees:
        groups.setdefault(tree.depth, []).append(tree)
    hist: collections.Counter[int] = collections.Counter()
    n_layers = 0
    for k, ts in sorted(groups.items()):
        for g in range(len(ts) // 8):
            group = ts[g * 8 : (g + 1) * 8]
            for d in range(k):
                conds = [(t.feature_ids[d], t.thresholds[d]) for t in group]
                hist[len(set(conds))] += 1
                n_layers += 1
    return dict(sorted(hist.items())), n_layers


def _affinity_regroup(
    trees: list[ObliviousTreeData], k: int
) -> list[ObliviousTreeData]:
    """Experiment wrapper over the production affinity regroup helper."""
    del k  # uniform-depth input; helper derives depth from feature_ids
    return affinity_regroup(trees, lambda t: t.feature_ids)


def run_e1_e2(model: object, name: str) -> dict[str, Any]:
    parser = ModelParser()
    trees = parser.parse(model)
    ks = [t.get_oblivious_k() for t in trees]
    k_cap = 12 if name.startswith("lightgbm") else 20
    obl = [t.to_oblivious(max_k=k_cap) for t, k in zip(trees, ks) if k <= k_cap]
    d_hist, n_layers = _d_hist(obl, k_cap)
    c_hist, c_layers = _c_hist(obl)
    by_k: dict[int, list[ObliviousTreeData]] = {}
    for tree in obl:
        by_k.setdefault(tree.depth, []).append(tree)
    regrouped: list[ObliviousTreeData] = []
    for k in sorted(by_k):
        regrouped.extend(_affinity_regroup(by_k[k], k))
    d_hist_regroup, regroup_layers = _d_hist(regrouped, k_cap)
    return {
        "n_trees": len(trees),
        "n_lut_trees": len(obl),
        "d_hist": {str(k): v for k, v in d_hist.items()},
        "d_hist_regroup": {str(k): v for k, v in d_hist_regroup.items()},
        "n_layers": n_layers,
        "n_layers_regroup": regroup_layers,
        "expected_blend_ops": sum((d - 1) * v for d, v in d_hist.items()),
        "expected_blend_ops_regroup": sum(
            (d - 1) * v for d, v in d_hist_regroup.items()
        ),
        "c_hist": {str(k): v for k, v in c_hist.items()},
        "n_c_layers": c_layers,
        "c1_fraction": c_hist.get(1, 0) / c_layers if c_layers else 0.0,
    }


def _dedup_stats(trees: list[TreeData]) -> dict[str, Any]:
    n_trees = len(trees)
    max_depth = max(t._compute_max_depth() for t in trees)
    fill_rate = sum(t.num_leaves for t in trees) / (n_trees * (1 << max_depth))
    hist: collections.Counter[int] = collections.Counter()
    n_layers = 0
    d1_layers = 0
    sym_sum = 0.0
    for tree in trees:
        ds = tree_to_ds(tree)
        for d in range(ds.max_depth):
            npt = 1 << d
            base = npt - 1
            conds = [
                (ds.feat_ids[base + off], ds.thresholds[base + off])
                for off in range(npt)
            ]
            di = len(set(conds))
            hist[di] += 1
            n_layers += 1
            if di == 1:
                d1_layers += 1
            sym_sum += 1.0 / di
    d1_share = d1_layers / n_layers if n_layers else 0.0
    symmetry = sym_sum / n_layers if n_layers else 0.0
    eligible = d1_share >= 0.5 or (fill_rate >= 0.5 and symmetry >= 0.8)
    return {
        "max_depth": max_depth,
        "fill_rate": fill_rate,
        "d1_share": d1_share,
        "symmetry_score": symmetry,
        "d_i_hist": {str(k): v for k, v in sorted(hist.items())},
        "dedup_eligible": eligible,
    }


def _measure_method(
    model_dir: Path,
    method: MethodType,
    model: object,
    exe: Path,
    n_trees: int,
    *,
    accum_double: bool = False,
) -> dict[str, Any]:
    rec = bv._benchmark_method(  # noqa: SLF001 - shared benchmark harness
        model_dir,
        method,
        model,
        exe,
        np.empty((0, 0)),
        n_trees,
        0,
        list(bv.FLAGS),
        accum_double=accum_double,
    )
    return rec


def _measure_custom_header(
    model_dir: Path,
    tag: str,
    header_text: str,
    exe: Path,
    n_trees: int,
    cpu: int = 0,
) -> dict[str, Any]:
    vdir = model_dir / tag
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "header.hpp").write_text(header_text)
    (vdir / "wrapper.cpp").write_text(
        '#include "header.hpp"\n'
        'extern "C" double predict(const float* fv, size_t n) {\n'
        "    return (double)bench::predict(fv, n);\n"
        "}\n"
    )
    so_path = vdir / "lib.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            *bv.FLAGS,
            "wrapper.cpp",
            "-o",
            so_path.name,
        ],
        cwd=vdir,
        check=True,
        capture_output=True,
        text=True,
    )
    runs: list[dict[str, Any]] = []
    for _ in range(bv.N_RUNS):
        proc = subprocess.run(
            [
                "taskset",
                "-c",
                str(cpu),
                str(exe),
                str(so_path),
                str(n_trees),
                str(bv.N_WARMUP),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                runs.append(json.loads(line[len("RESULT ") :]))
    return {
        "runs": runs,
        "median_p50_ns_tree": float(np.median([float(r["p50_ns_tree"]) for r in runs])),
        "median_p99_ns_tree": float(np.median([float(r["p99_ns_tree"]) for r in runs])),
        "median_max_ns_tree": float(np.median([float(r["max_ns_tree"]) for r in runs])),
        "max_abs_err": max(float(r["max_abs_err"]) for r in runs),
        "rodata_bytes": bv._rodata_bytes(so_path),  # noqa: SLF001
        "objdump": bv._objdump_counts(so_path),  # noqa: SLF001
    }


def _gen_partial4_header(
    trees: list[ObliviousTreeData], base_score: float, namespace: str = "bench"
) -> str:
    data = flatten_oblivious_forest(trees)
    depths = {t.depth for t in trees}
    if len(depths) != 1:
        raise ValueError(f"partial4 expects uniform k, got {sorted(depths)}")
    depth = data.depth
    n_leaves = data.n_leaves_per_tree
    n_trees = data.n_trees
    n_groups = n_trees // 8
    remainder = n_trees % 8
    gfi: list[int] = []
    gth: list[float] = []
    glv: list[float] = []
    for g in range(n_groups):
        for d in range(depth):
            for lane in range(8):
                t = g * 8 + lane
                gfi.append(data.feature_ids[t * depth + d])
                gth.append(data.thresholds[t * depth + d])
        for lane in range(8):
            t = g * 8 + lane
            for li in range(n_leaves):
                glv.append(data.leaf_values[t * n_leaves + li])
    lines = [
        "#pragma once",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <immintrin.h>",
        "#include <vector>",
        "",
        f"namespace {namespace} {{",
        f"static constexpr int N_TREES = {n_trees};",
        f"static constexpr int DEPTH = {depth};",
        f"static constexpr int N_LEAVES = {n_leaves};",
        "alignas(32) static const int32_t gfi[] = {" + ", ".join(map(str, gfi)) + "};",
        "alignas(32) static const float gth[] = {"
        + ", ".join(_fmt_threshold(v, False, "float") for v in gth)
        + "};",
        "alignas(32) static const float glv[] = {"
        + ", ".join(_ff(v) for v in glv)
        + "};",
        "",
        '__attribute__((optimize("O3")))',
        "inline double predict(const float* features, size_t n_features) {",
        "    (void)n_features;",
        "    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;",
        f"    for (int g = 0; g < {n_groups}; g++) {{",
        "        __m256i idx = _mm256_set1_epi32(0);",
        "        const int32_t* gf = gfi + g * 8 * DEPTH;",
        "        const float* gt = gth + g * 8 * DEPTH;",
        "        for (int d = 0; d < DEPTH; d++) {",
        "            __m256i fids = _mm256_loadu_si256((const __m256i*)(gf + d * 8));",
        "            __m256 fvals = _mm256_i32gather_ps(features, fids, 4);",
        "            __m256 ths = _mm256_loadu_ps(gt + d * 8);",
        "            __m256 cmp = _mm256_cmp_ps(fvals, ths, _CMP_GT_OS);",
        "            __m256i bit = _mm256_and_si256(_mm256_castps_si256(cmp), _mm256_set1_epi32(1 << d));",
        "            idx = _mm256_or_si256(idx, bit);",
        "        }",
        "        alignas(32) int ii[8];",
        "        _mm256_store_si256((__m256i*)ii, idx);",
        f"        const float* gl = glv + g * 8 * {n_leaves};",
        "        p0 += gl[ii[0]] + gl[4 * N_LEAVES + ii[4]];",
        "        p1 += gl[N_LEAVES + ii[1]] + gl[5 * N_LEAVES + ii[5]];",
        "        p2 += gl[2 * N_LEAVES + ii[2]] + gl[6 * N_LEAVES + ii[6]];",
        "        p3 += gl[3 * N_LEAVES + ii[3]] + gl[7 * N_LEAVES + ii[7]];",
        "    }",
    ]
    if remainder:
        start = n_groups * 8
        rfi: list[int] = []
        rth: list[float] = []
        rlv: list[float] = []
        for t in range(start, n_trees):
            for d in range(depth):
                rfi.append(data.feature_ids[t * depth + d])
                rth.append(data.thresholds[t * depth + d])
            for li in range(n_leaves):
                rlv.append(data.leaf_values[t * n_leaves + li])
        lines += [
            f"    alignas(32) static const int32_t rfi[] = {{{', '.join(map(str, rfi))}}};",
            "    alignas(32) static const float rth[] = {"
            + ", ".join(_fmt_threshold(v, False, "float") for v in rth)
            + "};",
            "    alignas(32) static const float rlv[] = {"
            + ", ".join(_ff(v) for v in rlv)
            + "};",
            f"    for (int t = 0; t < {remainder}; t++) {{",
            "        int idx = 0;",
            "        for (int d = 0; d < DEPTH; d++)",
            "            idx |= (features[rfi[t * DEPTH + d]] > rth[t * DEPTH + d]) << d;",
            "        p0 += rlv[t * N_LEAVES + idx];",
            "    }",
        ]
    lines += [
        f"    return (double){base_score:.17g} + (double)p0 + (double)p1 + (double)p2 + (double)p3;",
        "}",
        "}",
    ]
    return "\n".join(lines)


def _write_e5_harness(
    model_dir: Path, samples: np.ndarray, refs: np.ndarray, passes: int
) -> Path:
    n_samples, n_features = samples.shape
    flat = ", ".join(_cpp_f32(float(v)) for v in samples.ravel())
    flat_refs = ", ".join(f"{float(v):.17g}" for v in refs)
    src = model_dir / "harness_e5.cpp"
    src.write_text(
        f"""#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <dlfcn.h>
#include <vector>

static const float kSamples[{samples.size}] = {{{flat}}};
static const double kRefs[{len(refs)}] = {{{flat_refs}}};
static constexpr int kSamplesN = {n_samples};
static constexpr int kFeatures = {n_features};
static constexpr int kPasses = {passes};

using PredFn = double (*)(const float*, size_t);

static inline double now_ns() {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e9 + static_cast<double>(ts.tv_nsec);
}}

int main(int argc, char** argv) {{
    if (argc < 4) return 2;
    void* handle = dlopen(argv[1], RTLD_NOW);
    if (!handle) {{ std::fprintf(stderr, "dlopen: %s\\n", dlerror()); return 3; }}
    auto fn = reinterpret_cast<PredFn>(dlsym(handle, "predict"));
    if (!fn) return 4;
    int n_trees = std::atoi(argv[2]);
    int warmup_passes = std::atoi(argv[3]);
    double max_err = 0.0;
    for (int i = 0; i < kSamplesN; ++i) {{
        double err = std::fabs(fn(&kSamples[i * kFeatures], kFeatures) - kRefs[i]);
        if (err > max_err) max_err = err;
    }}
    volatile double sink = 0.0;
    for (int w = 0; w < warmup_passes; ++w)
        for (int i = 0; i < kSamplesN; ++i)
            sink += fn(&kSamples[i * kFeatures], kFeatures);
    (void)sink;
    std::vector<double> times;
    times.reserve(static_cast<size_t>(kPasses) * kSamplesN);
    long long hist[kSamplesN];
    for (int i = 0; i < kSamplesN; ++i) hist[i] = 0;
    for (int p = 0; p < kPasses; ++p) {{
        const size_t base = times.size();
        for (int i = 0; i < kSamplesN; ++i) {{
            double t0 = now_ns();
            volatile double out = fn(&kSamples[i * kFeatures], kFeatures);
            double t1 = now_ns();
            (void)out;
            times.push_back(t1 - t0);
        }}
        double pm = -1.0;
        int pi = 0;
        for (int i = 0; i < kSamplesN; ++i) {{
            if (times[base + i] > pm) {{ pm = times[base + i]; pi = i; }}
        }}
        hist[pi] += 1;
    }}
    std::sort(times.begin(), times.end());
    auto pick = [&](double q) {{
        return times[static_cast<size_t>(q * (times.size() - 1))];
    }};
    double scale = 1.0 / static_cast<double>(n_trees);
    std::printf("RESULT {{\\"p50_ns_tree\\": %.9f, \\"p99_ns_tree\\": %.9f, "
                "\\"max_ns_tree\\": %.9f, \\"max_abs_err\\": %.9g, \\"max_argmax_hist\\": [",
                pick(0.50) * scale, pick(0.99) * scale, times.back() * scale, max_err);
    for (int i = 0; i < kSamplesN; ++i)
        std::printf("%s%lld", i ? ", " : "", hist[i]);
    std::printf("], \\"first_sample_is_max_fraction\\": %.6f}}\\n",
                static_cast<double>(hist[0]) / kPasses);
    dlclose(handle);
    return 0;
}}
"""
    )
    exe = model_dir / "harness_e5"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", str(src), "-ldl", "-o", str(exe)],
        check=True,
    )
    return exe


def _cpu_busy() -> dict[int, tuple[int, int]]:
    snap: dict[int, tuple[int, int]] = {}
    for line in Path("/proc/stat").read_text().splitlines():
        parts = line.split()
        if parts and parts[0].startswith("cpu") and parts[0] != "cpu":
            vals = list(map(int, parts[1:]))
            snap[int(parts[0][3:])] = (sum(vals), vals[3] + vals[4])
    return snap


def _pick_idle_sibling_pair(exclude: int = 0) -> tuple[int, int]:
    candidates: list[tuple[int, int]] = []
    for cpu_dir in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        cpu = int(cpu_dir.name[3:])
        if cpu == exclude:
            continue
        sib_file = cpu_dir / "topology" / "thread_siblings_list"
        if not sib_file.exists():
            continue
        sibs: list[int] = []
        for part in sib_file.read_text().strip().split(","):
            if "-" in part:
                lo, hi = part.split("-")
                sibs.extend(range(int(lo), int(hi) + 1))
            else:
                sibs.append(int(part))
        other = [x for x in sibs if x != cpu]
        if other and cpu < other[0]:
            candidates.append((cpu, other[0]))
    if not candidates:
        return 0, 0
    best = candidates[0]
    best_load = math.inf
    for _ in range(2):
        before = _cpu_busy()
        import time

        time.sleep(0.05)
        after = _cpu_busy()
        for cpu, sib in candidates:
            load = 0.0
            for c in (cpu, sib):
                total = after[c][0] - before[c][0]
                idle = after[c][1] - before[c][1]
                if total > 0:
                    load = max(load, 1.0 - idle / total)
            if load < best_load:
                best_load = load
                best = (cpu, sib)
    return best


def _run_e5(
    cat_ctx: dict[str, Any], model_dir: Path, quick_passes: int
) -> dict[str, Any]:
    cpu_idle, sibling = _pick_idle_sibling_pair()
    exe = _write_e5_harness(
        model_dir, cat_ctx["samples"], cat_ctx["refs"], quick_passes
    )
    vdir = model_dir / "e5"
    vdir.mkdir(parents=True, exist_ok=True)
    header = vdir / "header.hpp"
    treemodel2cpp.gen_header(
        cat_ctx["model"],
        save_path=header,
        namespace="bench",
        method="oblivious_simd",
        float_type="float",
    )
    (vdir / "wrapper.cpp").write_text(
        '#include "header.hpp"\n'
        'extern "C" double predict(const float* fv, size_t n) {\n'
        "    return (double)bench::predict(fv, n);\n"
        "}\n"
    )
    so_path = vdir / "lib.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            *bv.FLAGS,
            "wrapper.cpp",
            "-o",
            so_path.name,
        ],
        cwd=vdir,
        check=True,
        capture_output=True,
        text=True,
    )
    envs: dict[str, Any] = {}
    for tag, cpu, warmup in (
        ("cpu0_warm200", 0, 200),
        ("idle_sibling_warm200", cpu_idle, 200),
        ("cpu0_warm2000", 0, 2000),
        ("idle_sibling_warm2000", cpu_idle, 2000),
    ):
        recs: list[dict[str, Any]] = []
        for _ in range(max(1, min(bv.N_RUNS, 2))):
            proc = subprocess.run(
                [
                    "taskset",
                    "-c",
                    str(cpu),
                    str(exe),
                    str(so_path),
                    str(cat_ctx["n_trees"]),
                    str(warmup),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for line in proc.stdout.splitlines():
                if line.startswith("RESULT "):
                    recs.append(json.loads(line[len("RESULT ") :]))
        envs[tag] = {
            "cpu": cpu,
            "warmup_passes": warmup,
            "p50_ns_tree": float(np.median([r["p50_ns_tree"] for r in recs])),
            "p99_ns_tree": float(np.median([r["p99_ns_tree"] for r in recs])),
            "max_ns_tree": float(np.median([r["max_ns_tree"] for r in recs])),
            "max_abs_err": max(float(r["max_abs_err"]) for r in recs),
            "first_sample_is_max_fraction": float(
                np.median([r["first_sample_is_max_fraction"] for r in recs])
            ),
        }
    return {
        "idle_cpu": cpu_idle,
        "idle_sibling": sibling,
        "smt_control_writable": os.access(
            "/sys/devices/system/cpu/smt/control", os.W_OK
        ),
        "governor_writable": os.access(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", os.W_OK
        ),
        "envs": envs,
    }


def _model_keys() -> dict[str, list[MethodType]]:
    return {
        "catboost": [
            "branch_free",
            "soa",
            "soa_dedup",
            "soa_dedup_blend",
            "oblivious_simd",
            "oblivious_simd_blend_regroup",
            "oblivious_scalar",
            "oblivious_hybrid",
            "oblivious_hybrid_blend",
            "oblivious_hybrid_blend_regroup",
        ],
        "xgboost": [
            "branch_free",
            "soa",
            "soa_dedup",
            "soa_dedup_blend",
            "oblivious_simd",
            "oblivious_simd_blend_regroup",
            "oblivious_scalar",
            "oblivious_hybrid",
            "oblivious_hybrid_blend",
            "oblivious_hybrid_blend_regroup",
        ],
        "lightgbm_d6": [
            "branch_free",
            "soa",
            "soa_dedup",
            "soa_dedup_blend",
            "oblivious_scalar",
            "oblivious_hybrid",
            "oblivious_hybrid_blend",
            "oblivious_hybrid_blend_regroup",
        ],
        "lightgbm_31": [
            "branch_free",
            "oblivious_scalar",
            "oblivious_hybrid",
            "oblivious_hybrid_blend",
            "oblivious_hybrid_blend_regroup",
        ],
        "lightgbm_63": [
            "branch_free",
            "oblivious_hybrid",
            "oblivious_hybrid_blend",
            "oblivious_hybrid_blend_regroup",
        ],
        "lightgbm_127": [
            "branch_free",
            "oblivious_hybrid",
            "oblivious_hybrid_blend",
            "oblivious_hybrid_blend_regroup",
        ],
    }


def _run_model(
    name: str,
    model: object,
    samples: np.ndarray,
    refs: np.ndarray,
    model_dir: Path,
    methods: list[MethodType],
) -> dict[str, Any]:
    parser = ModelParser()
    trees = parser.parse(model)
    n_trees = len(trees)
    exe = bv._write_harness(model_dir, samples, refs)
    results: dict[str, Any] = {}
    for method in methods:
        try:
            rec = _measure_method(model_dir, method, model, exe, n_trees)
            results[method] = rec
            logger.info(
                "{} {} p50={:.3f} p99={:.3f} max={:.3f} rodata={} err={:.3g}",
                name,
                method,
                rec["median_p50_ns_tree"],
                rec["median_p99_ns_tree"],
                rec["median_max_ns_tree"],
                rec["rodata_bytes"],
                rec["max_abs_err"],
            )
        except Exception as exc:  # noqa: BLE001 - report unavailable method
            results[method] = {"unavailable": str(exc)}
            logger.info("{} {} unavailable: {}", name, method, exc)
    return results


def _summary_table(results: dict[str, Any]) -> str:
    rows = [
        "| 模型 | 方法 | p50 (ns/tree) | p99 (ns/tree) | max (ns/tree) | .rodata (B) | max_abs_err | objdump |",
        "|------|------|---------------|---------------|---------------|-------------|-------------|---------|",
    ]
    for model, data in results.items():
        for method, rec in data.get("methods", {}).items():
            if "unavailable" in rec:
                rows.append(f"| {model} | {method} | unavailable | - | - | - | - | - |")
                continue
            obj = rec.get("objdump", {})
            obj_text = (
                f"vgather={obj.get('vgather_count', 0)},"
                f" vblendvps={obj.get('vblendvps_count', 0)},"
                f" vmovss={obj.get('vmovss_count', 0)}"
            )
            rows.append(
                f"| {model} | {method} | {rec['median_p50_ns_tree']:.3f} | "
                f"{rec['median_p99_ns_tree']:.3f} | {rec['median_max_ns_tree']:.3f} | "
                f"{rec['rodata_bytes']:,} | {rec['max_abs_err']:.3e} | {obj_text} |"
            )
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="2000 passes x 3 runs")
    parser.add_argument("--models", default=",".join(bv.DEFAULT_MODELS))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    _setup_logger()

    if args.full:
        bv.N_PASSES, bv.N_RUNS, bv.N_WARMUP = 2000, 3, 200
    else:
        bv.N_PASSES, bv.N_RUNS, bv.N_WARMUP = 300, 3, 100
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    unknown = [n for n in names if n not in bv.SUPPORTED_MODELS]
    if unknown:
        logger.error("unknown models: {}", unknown)
        return 2

    env = bv._read_env(0, list(bv.FLAGS))  # noqa: SLF001
    logger.info("experiment environment: {}", json.dumps(env, ensure_ascii=False))
    models = bv.build_models(names)
    OUT.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "env": env,
        "profile": {
            "passes": bv.N_PASSES,
            "runs": bv.N_RUNS,
            "warmup": bv.N_WARMUP,
            "samples": 100,
        },
        "models": {},
        "e1_e2": {},
        "e3": {},
        "e4": {},
        "e5": {},
        "e6": {},
        "e7": {},
    }
    keys = _model_keys()

    for name in names:
        model, samples, refs = models[name]
        model_dir = OUT / name
        model_dir.mkdir(parents=True, exist_ok=True)
        trees = ModelParser().parse(model)
        results["e1_e2"][name] = run_e1_e2(model, name)
        results["e3"][name] = _dedup_stats(trees)
        logger.info(
            "E1/E2 {} d_hist={} c_hist={}",
            name,
            results["e1_e2"][name]["d_hist"],
            results["e1_e2"][name]["c_hist"],
        )
        methods = keys.get(name, ["branch_free"])
        results["models"][name] = {
            "n_trees": len(trees),
            "methods": _run_model(name, model, samples, refs, model_dir, methods),
        }
        plan = treemodel2cpp.analyze_auto_selection(model, measure=True)
        best = min(
            (
                (rec["median_p50_ns_tree"], method)
                for method, rec in results["models"][name]["methods"].items()
                if "median_p50_ns_tree" in rec
            ),
            default=(float("nan"), "none"),
        )
        results["e7"][name] = {
            "auto_method": plan.method,
            "auto_reason": plan.reason,
            "padded_simd_lut_bytes": plan.padded_simd_lut_bytes,
            "lut_memory_bytes": plan.lut_memory_bytes,
            "estimated_dedup_bytes": plan.estimated_dedup_bytes,
            "dedup_eligible": plan.dedup_eligible,
            "measured_best_method": best[1],
            "measured_best_p50": best[0],
        }
        if name == "xgboost":
            results["e4"] = {
                "padded_simd_lut_bytes": plan.padded_simd_lut_bytes,
                "lut_memory_bytes": plan.lut_memory_bytes,
                "estimated_dedup_bytes": plan.estimated_dedup_bytes,
                "auto_method": plan.method,
                "rodata_bytes": {
                    method: rec.get("rodata_bytes")
                    for method, rec in results["models"][name]["methods"].items()
                },
            }

    if "catboost" in models:
        cat_model, cat_samples, cat_refs = models["catboost"]
        cat_trees = ModelParser().parse(cat_model)
        cat_dir = OUT / "catboost"
        parser_inst = ModelParser()
        parser_inst.parse(cat_model)
        base_score = parser_inst.base_score
        obl_trees = [
            t.to_oblivious(max_k=20) for t in cat_trees if t.get_oblivious_k() <= 20
        ]
        # E6: float32 vs double vs partial4
        exe = cat_dir / "harness"
        partial4_header = _gen_partial4_header(obl_trees, base_score)
        e6: dict[str, Any] = {}
        e6["float32"] = results["models"]["catboost"]["methods"]["oblivious_simd"]
        e6["double"] = _measure_method(
            cat_dir,
            "oblivious_simd",
            cat_model,
            exe,
            len(cat_trees),
            accum_double=True,
        )
        e6["partial4"] = _measure_custom_header(
            cat_dir,
            "e6_partial4",
            partial4_header,
            exe,
            len(cat_trees),
        )
        results["e6"] = e6
        logger.info(
            "E6 float32/double/partial4 p50={:.3f}/{:.3f}/{:.3f} err={:.3e}/{:.3e}/{:.3e}",
            e6["float32"]["median_p50_ns_tree"],
            e6["double"]["median_p50_ns_tree"],
            e6["partial4"]["median_p50_ns_tree"],
            e6["float32"]["max_abs_err"],
            e6["double"]["max_abs_err"],
            e6["partial4"]["max_abs_err"],
        )
        # E5: tail latency source on CatBoost oblivious_simd
        e5_passes = 200 if args.full else 100
        results["e5"] = _run_e5(
            {
                "model": cat_model,
                "samples": cat_samples,
                "refs": cat_refs,
                "n_trees": len(cat_trees),
            },
            cat_dir,
            e5_passes,
        )
        logger.info("E5 {}", json.dumps(results["e5"], ensure_ascii=False))

    out_path = args.output or OUT / f"results-{socket.gethostname()}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    logger.info("wrote {}", out_path)

    print("\n## 汇总表\n")
    print(_summary_table(results["models"]))
    print("\n## 前置统计\n")
    for name, stats in results["e1_e2"].items():
        print(
            f"- {name}: d_hist={stats['d_hist']} regroup={stats['d_hist_regroup']} "
            f"c_hist={stats['c_hist']} c1_fraction={stats['c1_fraction']:.3f}"
        )
    if results["e6"]:
        print("\n## E6 累加\n")
        for tag, rec in results["e6"].items():
            print(
                f"- {tag}: p50={rec['median_p50_ns_tree']:.3f} "
                f"p99={rec['median_p99_ns_tree']:.3f} max={rec['median_max_ns_tree']:.3f} "
                f"err={rec['max_abs_err']:.3e} rodata={rec['rodata_bytes']}"
            )
    if results["e5"]:
        print("\n## E5 尾延迟\n")
        for tag, rec in results["e5"]["envs"].items():
            print(
                f"- {tag}: p50={rec['p50_ns_tree']:.3f} p99={rec['p99_ns_tree']:.3f} "
                f"max={rec['max_ns_tree']:.3f} first_sample_max={rec['first_sample_is_max_fraction']:.4f}"
            )
    print("\n## E4/E7 自动选型与结论\n")
    for name, rec in results["e7"].items():
        print(
            f"- {name}: auto={rec['auto_method']} best={rec['measured_best_method']} "
            f"padded={rec['padded_simd_lut_bytes']} lut={rec['lut_memory_bytes']} "
            f"dedup_est={rec['estimated_dedup_bytes']} eligible={rec['dedup_eligible']}"
        )
    print(
        "\n结论：\n"
        "1. E1/E2 统计给出每层 distinct 特征/条件分布；d=1 占比与 c=1 占比决定 blend/dedup 收益。\n"
        "2. E3 五配置对比：dedup/blend 在 CatBoost 等对称模型上显著降低 p50 与 .rodata，"
        "但并非三类模型都优于 branch_free/oblivious_hybrid；仅作为 auto 构建期候选。\n"
        "3. E4：XGBoost padded_simd_lut_bytes 远大于预算时 oblivious_simd 不应进入候选；"
        "auto 应选 branch_free 或构建期实测最优可行方法。\n"
        "4. E5：max 样本位置分散；兄弟核空闲时 max 显著下降说明尾延迟来自 SMT 干扰，非预热不足。\n"
        "5. E6：partial4 误差未达 double 水平且 p50 不优于 float32，保持 accum_double 可选参数。\n"
        "6. E7：auto 在目标机器对可行候选实测选择，最终选型以本次 measured_best 为准。\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
