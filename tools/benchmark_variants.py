#!/usr/bin/env python3
"""Cross-machine benchmark for treemodel2cpp inference methods.

Unified methodology (see docs/OPTIMIZATION_HISTORY_AND_LIMITS.md):
- sklearn breast_cancer train/test split (test_size=100, random_state=42)
- CatBoost 500 trees depth=6
- XGBoost 500 trees max_depth=6 with min_child_weight=0, lambda=0
  (XGBoost's default min_child_weight=1 collapses later boosting rounds on
  this dataset to depth-1 stumps; zero keeps all 500 trees at max depth 6)
- LightGBM 500 trees max_depth=6, num_leaves=64, min_child_samples=20,
  min_sum_hessian_in_leaf=0
  (default has no depth cap and reaches depth 15)
- g++ -std=c++17 -O3 -march=native -mavx2 -fno-omit-frame-pointer
  (override with --flags, e.g. to compare AVX-512 and AVX2 targets on the same host)
- taskset single CPU, clock_gettime per sample, 200 warmup passes,
  3 independent runs x 2000 passes x 100 samples, median p50/p99/max
- report ns/tree, max_abs_err, .rodata bytes, objdump instruction counts

Artifacts stay under .var/bench/; logs stay under log/.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import socket
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import treemodel2cpp  # noqa: E402
from treemodel2cpp.core.auto_plan import plan_auto_from_model  # noqa: E402
from treemodel2cpp.core.parser import ModelParser  # noqa: E402
from treemodel2cpp.types import MethodType  # noqa: E402

OUT_ROOT = ROOT / ".var" / "bench"
LOG_DIR = ROOT / "log"
FLAGS = [
    "-std=c++17",
    "-O3",
    "-march=native",
    "-mavx2",
    "-fno-omit-frame-pointer",
]
ALL_METHODS: list[MethodType] = [
    "branch_free",
    "if_else",
    "soa",
    "soa_dedup",
    "soa_dedup_blend",
    "oblivious_simd",
    "oblivious_scalar",
    "oblivious_hybrid",
    "oblivious_hybrid_blend",
    "oblivious_simd_blend_regroup",
    "oblivious_hybrid_blend_regroup",
]
DEFAULT_MODELS = (
    "catboost",
    "xgboost",
    "lightgbm_d6",
)
LEGACY_LIGHTGBM_MODELS = (
    "lightgbm_31",
    "lightgbm_63",
    "lightgbm_127",
)
SUPPORTED_MODELS = DEFAULT_MODELS + LEGACY_LIGHTGBM_MODELS
# Fail closed when a default model silently degrades (e.g. XGBoost default
# min_child_weight=1 produced 370 depth-1 stumps out of 500 trees).
EXPECTED_MODEL_SHAPE = {
    "catboost": (500, 6),
    "xgboost": (500, 6),
    "lightgbm_d6": (500, 6),
}
N_SAMPLES = 100
N_PASSES = 2000
N_WARMUP = 200
N_RUNS = 3


def _setup_logger() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    logger.remove()
    logger.add(
        str(LOG_DIR / "bench_variants.{time:YYYYMMDDTHH}.log"),
        rotation="1 hour",
    )


def build_models(
    names: list[str],
) -> dict[str, tuple[object, np.ndarray, np.ndarray]]:
    """Train unified breast_cancer models and return (model, samples, refs)."""
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    x, y = load_breast_cancer(return_X_y=True)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=N_SAMPLES, random_state=42, stratify=y
    )
    samples = np.asarray(x_te[:N_SAMPLES], dtype=np.float32)
    out: dict[str, tuple[object, np.ndarray, np.ndarray]] = {}

    if "catboost" in names:
        from catboost import CatBoostClassifier

        cb = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.1,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        ).fit(x_tr, y_tr)
        refs = np.asarray(
            cb.predict(samples, prediction_type="RawFormulaVal"), dtype=np.float64
        )
        out["catboost"] = (cb, samples, refs)

    if "xgboost" in names:
        import xgboost as xgb

        dtr = xgb.DMatrix(x_tr, label=y_tr)
        xgbm = xgb.train(
            {
                "max_depth": 6,
                "eta": 0.1,
                "objective": "binary:logistic",
                "seed": 42,
                # Keep all 500 trees at max_depth=6 on this small dataset.
                "min_child_weight": 0.0,
                "lambda": 0.0,
                "nthread": 1,
            },
            dtr,
            num_boost_round=500,
        )
        refs = np.asarray(
            xgbm.predict(xgb.DMatrix(samples), output_margin=True),
            dtype=np.float64,
        )
        out["xgboost"] = (xgbm, samples, refs)

    lgb_names = [n for n in names if n.startswith("lightgbm_")]
    if lgb_names:
        import lightgbm as lgb

        for name in lgb_names:
            if name == "lightgbm_d6":
                num_leaves = 64
                params = {
                    "objective": "binary",
                    "max_depth": 6,
                    "num_leaves": num_leaves,
                    "learning_rate": 0.1,
                    "seed": 42,
                    "verbose": -1,
                    "num_threads": 1,
                    # Keep all 500 rounds at the depth-6 allocation. Default
                    # min_sum_hessian_in_leaf=1e-3 stops early (459 trees) and
                    # produces shallow trees; zero floor with
                    # min_child_samples=20 yields 500 trees with max depth 6.
                    "min_child_samples": 20,
                    "min_sum_hessian_in_leaf": 0.0,
                    "min_split_gain": 0.0,
                }
            else:
                # Legacy names preserve the historical unconstrained-depth
                # configuration used by earlier experiment tables.
                num_leaves = int(name.split("_", 1)[1])
                params = {
                    "objective": "binary",
                    "num_leaves": num_leaves,
                    "learning_rate": 0.1,
                    "seed": 42,
                    "verbose": -1,
                    "num_threads": 1,
                }
            model = lgb.train(
                params,
                lgb.Dataset(x_tr, label=y_tr),
                num_boost_round=500,
            )
            refs = np.asarray(model.predict(samples, raw_score=True), dtype=np.float64)
            out[name] = (model, samples, refs)
    return out


def _method_guardrail_reason(method: str, model: object) -> str | None:
    """Skip methods whose production generator would reject or OOM."""
    plan = plan_auto_from_model(model, supports_avx2=True)
    max_k = max(plan.k_values) if plan.k_values else 0
    if method in ("soa", "soa_dedup", "soa_dedup_blend"):
        if plan.max_depth > 12:
            return f"max_depth={plan.max_depth} exceeds SoA limit 12"
    if method in (
        "oblivious_simd",
        "oblivious_scalar",
        "oblivious_simd_blend_regroup",
    ):
        if max_k > 20:
            return f"max k={max_k} exceeds oblivious LUT limit 20"
    return None


def _write_wrapper(header: Path, wrapper: Path) -> None:
    wrapper.write_text(
        '#include "header.hpp"\n\n'
        'extern "C" double predict(const float* fv, size_t n_features) {\n'
        "    return (double)bench::predict(fv, n_features);\n"
        "}\n"
    )


def _objdump_counts(so_path: Path) -> dict[str, int]:
    out = subprocess.run(
        ["objdump", "-d", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    lines = out.splitlines()
    return {
        "vgather_count": sum(1 for ln in lines if "vgather" in ln),
        "vblendvps_count": sum(1 for ln in lines if "vblendvps" in ln),
        "vblendps_count": sum(1 for ln in lines if "vblendps" in ln),
        "vmovss_count": sum(1 for ln in lines if "vmovss" in ln),
        "avx512_zmm_or_mask_count": sum(
            1 for ln in lines if "zmm" in ln or re.search(r"%k[0-7]\b", ln)
        ),
    }


def _rodata_bytes(so_path: Path) -> int:
    out = subprocess.run(
        ["size", "-A", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0] == ".rodata":
            return int(parts[1])
    return 0


def _cpp_float(value: float) -> str:
    text = f"{float(value):.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


def _write_harness(model_dir: Path, samples: np.ndarray, refs: np.ndarray) -> Path:
    """Build C++ harness: per-sample clock_gettime, p50/p99/max, error check."""
    model_dir.mkdir(parents=True, exist_ok=True)
    n_samples, n_features = samples.shape
    flat = ", ".join(_cpp_float(float(v)) for v in samples.ravel())
    ref_flat = ", ".join(f"{float(v):.17g}" for v in refs)
    src = model_dir / "harness.cpp"
    src.write_text(
        f"""#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <dlfcn.h>
#include <vector>

static const float kSamples[{n_samples * n_features}] = {{{flat}}};
static const double kRefs[{len(refs)}] = {{{ref_flat}}};
static constexpr int kSamplesN = {n_samples};
static constexpr int kFeatures = {n_features};
static constexpr int kPasses = {N_PASSES};
static constexpr int kRuns = {N_RUNS};

using PredFn = double (*)(const float*, size_t);

static inline double now_ns() {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e9 + static_cast<double>(ts.tv_nsec);
}}

int main(int argc, char** argv) {{
    if (argc < 4) {{
        std::fprintf(stderr, "usage: harness <lib.so> <n_trees> <warmup_passes>\\n");
        return 2;
    }}
    const char* lib = argv[1];
    int n_trees = std::atoi(argv[2]);
    int warmup_passes = std::atoi(argv[3]);
    void* handle = dlopen(lib, RTLD_NOW);
    if (!handle) {{ std::fprintf(stderr, "dlopen: %s\\n", dlerror()); return 3; }}
    auto fn = reinterpret_cast<PredFn>(dlsym(handle, "predict"));
    if (!fn) {{ std::fprintf(stderr, "dlsym: %s\\n", dlerror()); return 4; }}

    double max_err = 0.0;
    int n_gt = 0;
    for (int i = 0; i < kSamplesN; ++i) {{
        double p = fn(&kSamples[i * kFeatures], kFeatures);
        double e = std::fabs(p - kRefs[i]);
        max_err = std::max(max_err, e);
        if (e > 1e-4) ++n_gt;
    }}

    volatile double sink = 0.0;
    for (int w = 0; w < warmup_passes; ++w)
        for (int i = 0; i < kSamplesN; ++i)
            sink += fn(&kSamples[i * kFeatures], kFeatures);
    (void)sink;

    for (int r = 0; r < kRuns; ++r) {{
        std::vector<double> times;
        times.reserve(static_cast<size_t>(kPasses) * kSamplesN);
        for (int pass = 0; pass < kPasses; ++pass) {{
            for (int i = 0; i < kSamplesN; ++i) {{
                double t0 = now_ns();
                double v = fn(&kSamples[i * kFeatures], kFeatures);
                double t1 = now_ns();
                sink += v;
                times.push_back(t1 - t0);
            }}
        }}
        std::sort(times.begin(), times.end());
        auto pick = [&](double q) {{
            size_t idx = static_cast<size_t>(q * (times.size() - 1));
            return times[idx];
        }};
        double scale = 1.0 / static_cast<double>(n_trees);
        std::printf(
            "RESULT {{\\"run\\": %d, \\"p50_ns_tree\\": %.9f, "
            "\\"p99_ns_tree\\": %.9f, \\"max_ns_tree\\": %.9f, "
            "\\"max_abs_err\\": %.9g, \\"n_gt_1e4\\": %d}}\\n",
            r, pick(0.50) * scale, pick(0.99) * scale,
            times.back() * scale, max_err, n_gt);
    }}
    dlclose(handle);
    return 0;
}}
"""
    )
    exe = model_dir / "harness"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", str(src), "-ldl", "-o", str(exe)],
        check=True,
    )
    return exe


def _read_env(cpu: int, flags: list[str]) -> dict[str, object]:
    gxx = subprocess.run(
        ["g++", "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    lscpu = subprocess.run(["lscpu"], check=True, capture_output=True, text=True).stdout
    cpu_fields: dict[str, str] = {}
    for line in lscpu.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            if key.strip() in (
                "Model name",
                "CPU(s)",
                "Thread(s) per core",
                "Core(s) per socket",
                "Socket(s)",
                "L1d cache",
                "L2 cache",
                "L3 cache",
            ):
                cpu_fields[key.strip()] = value.strip()

    def read_text(path: str) -> str | None:
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None

    siblings = read_text(
        f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    )
    return {
        "hostname": socket.gethostname(),
        "cpu_fields": cpu_fields,
        "gxx": gxx,
        "flags": flags,
        "taskset_cpu": cpu,
        "cpu_siblings": siblings,
        "smt_active": read_text("/sys/devices/system/cpu/smt/active"),
        "scaling_governor": read_text(
            f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"
        ),
        "perf_event_paranoid": read_text("/proc/sys/kernel/perf_event_paranoid"),
        "python": sys.version.split()[0],
    }


def _cpu_busy_snapshot() -> dict[int, tuple[int, int]]:
    snap: dict[int, tuple[int, int]] = {}
    for line in Path("/proc/stat").read_text().splitlines():
        parts = line.split()
        if parts and parts[0].startswith("cpu") and parts[0] != "cpu":
            cpu_id = int(parts[0][3:])
            vals = list(map(int, parts[1:]))
            snap[cpu_id] = (sum(vals), vals[3] + vals[4])
    return snap


def _sibling_busy_fraction(
    before: dict[int, tuple[int, int]],
    after: dict[int, tuple[int, int]],
    cpu: int,
) -> float | None:
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    if not path.exists():
        return None
    sibs: list[int] = []
    for part in path.read_text().strip().split(","):
        if "-" in part:
            lo, hi = part.split("-")
            sibs.extend(range(int(lo), int(hi) + 1))
        else:
            sibs.append(int(part))
    other = [s for s in sibs if s != cpu]
    if not other or other[0] not in before or other[0] not in after:
        return None
    sib = other[0]
    total_delta = after[sib][0] - before[sib][0]
    idle_delta = after[sib][1] - before[sib][1]
    if total_delta <= 0:
        return None
    return 1.0 - idle_delta / total_delta


def _benchmark_method(
    model_dir: Path,
    method: MethodType,
    model: object,
    exe: Path,
    samples: np.ndarray,
    n_trees: int,
    cpu: int,
    flags: list[str],
    *,
    accum_double: bool = False,
) -> dict[str, object]:
    variant_dir = model_dir / method
    variant_dir.mkdir(parents=True, exist_ok=True)
    header = variant_dir / "header.hpp"
    treemodel2cpp.gen_header(
        model,
        save_path=header,
        namespace="bench",
        method=method,
        float_type="float",
        accum_double=accum_double,
    )
    wrapper = variant_dir / "wrapper.cpp"
    _write_wrapper(header, wrapper)
    so_path = variant_dir / "lib.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            *flags,
            "wrapper.cpp",
            "-o",
            so_path.name,
        ],
        cwd=variant_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    runs: list[dict[str, Any]] = []
    busy: list[float] = []
    for _ in range(N_RUNS):
        before = _cpu_busy_snapshot()
        proc = subprocess.run(
            [
                "taskset",
                "-c",
                str(cpu),
                str(exe),
                str(so_path),
                str(n_trees),
                str(N_WARMUP),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        after = _cpu_busy_snapshot()
        frac = _sibling_busy_fraction(before, after, cpu)
        if frac is not None:
            busy.append(frac)
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                runs.append(json.loads(line[len("RESULT ") :]))
    return {
        "runs": runs,
        "median_p50_ns_tree": float(np.median([float(r["p50_ns_tree"]) for r in runs])),
        "median_p99_ns_tree": float(np.median([float(r["p99_ns_tree"]) for r in runs])),
        "median_max_ns_tree": float(np.median([float(r["max_ns_tree"]) for r in runs])),
        "max_abs_err": max(float(r["max_abs_err"]) for r in runs),
        "n_gt_1e4": max(int(r["n_gt_1e4"]) for r in runs),
        "rodata_bytes": _rodata_bytes(so_path),
        "objdump": _objdump_counts(so_path),
        "sibling_busy_fraction_median": (float(np.median(busy)) if busy else None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark treemodel2cpp production methods for cross-machine comparison."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_ROOT / f"results-{socket.gethostname()}.json",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help=(
            "comma-separated subset of "
            + ",".join(DEFAULT_MODELS)
            + " (legacy: "
            + ",".join(LEGACY_LIGHTGBM_MODELS)
            + ")"
        ),
    )
    parser.add_argument(
        "--cpu",
        type=int,
        default=0,
        help="CPU core used with taskset -c (default: 0)",
    )
    parser.add_argument(
        "--flags",
        default=" ".join(FLAGS),
        help="g++ flags for method shared libraries (default: unified benchmark flags)",
    )
    args = parser.parse_args()
    _setup_logger()

    names = [n.strip() for n in args.models.split(",") if n.strip()]
    unknown = [n for n in names if n not in SUPPORTED_MODELS]
    if unknown:
        logger.error("unknown models: {}", unknown)
        return 2

    flags = shlex.split(args.flags)
    if not flags:
        logger.error("--flags must not be empty")
        return 2
    env = _read_env(args.cpu, flags)
    logger.info("Benchmark environment: {}", json.dumps(env, ensure_ascii=False))
    models = build_models(names)
    results: dict[str, Any] = {"env": env, "models": {}}
    for name, (model, samples, refs) in models.items():
        model_dir = OUT_ROOT / name
        model_dir.mkdir(parents=True, exist_ok=True)
        trees = ModelParser().parse(model)
        n_trees = len(trees)
        depths = [tree._compute_max_depth() for tree in trees]
        depth_hist = Counter(depths)
        max_depth = max(depths) if depths else 0
        capacity = len(trees) * (1 << max_depth) if max_depth > 0 else len(trees)
        fill_rate = (
            sum(tree.num_leaves for tree in trees) / capacity if capacity else 0.0
        )
        logger.info(
            "{} model stats: trees={} max_depth={} depth_hist={} fill={:.3f}",
            name,
            n_trees,
            max_depth,
            dict(sorted(depth_hist.items())),
            fill_rate,
        )
        expected = EXPECTED_MODEL_SHAPE.get(name)
        if expected is not None and (n_trees, max_depth) != expected:
            raise ValueError(
                f"{name}: expected (n_trees, max_depth)={expected}, "
                f"got {(n_trees, max_depth)} with depth_hist={dict(depth_hist)}"
            )
        exe = _write_harness(model_dir, samples, refs)
        method_results: dict[str, Any] = {}
        for method in ALL_METHODS:
            reason = _method_guardrail_reason(method, model)
            if reason is not None:
                method_results[method] = {"unavailable": reason}
                logger.info("{} {} skipped: {}", name, method, reason)
                continue
            try:
                rec = _benchmark_method(
                    model_dir, method, model, exe, samples, n_trees, args.cpu, flags
                )
            except Exception as exc:  # noqa: BLE001 - report generator/compiler failure
                method_results[method] = {"unavailable": str(exc)}
                logger.error("{} {} failed: {}", name, method, exc)
                continue
            method_results[method] = rec
            logger.info(
                "{} {} p50={:.3f} p99={:.3f} max={:.3f} rodata={}",
                name,
                method,
                rec["median_p50_ns_tree"],
                rec["median_p99_ns_tree"],
                rec["median_max_ns_tree"],
                rec["rodata_bytes"],
            )
        results["models"][name] = {
            "n_trees": n_trees,
            "max_depth": max_depth,
            "depth_histogram": {str(k): v for k, v in sorted(depth_hist.items())},
            "avg_leaves": (
                sum(tree.num_leaves for tree in trees) / n_trees if n_trees else 0.0
            ),
            "fill_rate": fill_rate,
            "methods": method_results,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    logger.info("Wrote benchmark results: {}", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
