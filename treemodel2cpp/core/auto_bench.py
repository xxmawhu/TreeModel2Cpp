"""Build-time microbenchmark for auto method selection.

DESIGN BACKGROUND:
    E7 (2026-12-24 Notion review) showed that the static auto rule's worst
    latency regret exceeds 1.5x (synthetic grid worst 3.25x, real XGBoost
    9.04x) because the optimal method depends on tree count/depth/fill rate,
    feature count, cache size and instruction set.  The review criterion
    requires replacing the final static choice with a build-time
    microbenchmark when worst regret > 1.5.

DESIGN RATIONALE:
    Computable guardrails in ``core.auto_plan`` still decide which methods
    are feasible (LUT k/budget/AVX2 prerequisites and SoA depth/fill/memory
    guardrails).  Among those feasible candidates, this module generates the
    real candidate headers with the production generators, compiles each to
    a temporary shared library on the target machine, and times predictions
    on deterministic synthetic samples derived from the model's own feature
    threshold ranges.  Three repetitions are timed and the median ns/sample
    is used; the fastest candidate is selected.  Explicit ``method=`` values
    in ``gen_header``/``build_so`` bypass this benchmark.

EVIDENCE:
    E7 grid (2026-12-24): static auto regret p50 1.65, p95 2.76, max 3.25
    on 96 synthetic configurations; real XGBoost 500 trees max_depth=6
    selected oblivious_simd 7.976 ns/tree vs branch_free 0.882 ns/tree
    (regret 9.04x).  CatBoost 500 trees selected oblivious_simd 3.146 vs
    branch_free 8.536 (regret 1.0).

DEPENDENCIES:
    Standard library + g++ available on the build machine (required to turn
    a selected header into a deployable .so anyway).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from .auto_plan import (
    DEFAULT_SOA_MAX_DEPTH,
    DEFAULT_SOA_MIN_FILL_RATE,
    AutoPlan,
)
from .tree import TreeData
from ..generators.cpp_generator import CPPGenerator
from ..generators.oblivious_hybrid_generator import ObliviousHybridGenerator
from ..generators.oblivious_scalar_generator import ObliviousScalarGenerator
from ..generators.oblivious_simd_generator import ObliviousSimdGenerator
from ..generators.soa_dedup_generator import SoaDedupGenerator
from ..generators.soa_nopad_generator import SoaNoPadGenerator

_BENCH_NAMESPACE = "tm2c_bench"
_BENCH_SAMPLES = 64
_BENCH_ROUNDS = 40
_BENCH_REPS = 3
_BENCH_WARMUP = 200

_CACHE: dict[tuple[Any, ...], tuple[str, dict[str, float]]] = {}


def feasible_candidates(plan: AutoPlan) -> list[str]:
    """Return feasible method candidates implied by static guardrails.

    Args:
        plan: Static AutoPlan from ``plan_auto_from_trees``.

    Returns:
        Ordered candidate list; ``branch_free`` is always included.
    """
    candidates = ["branch_free"]
    soa_ok = (
        plan.max_depth <= DEFAULT_SOA_MAX_DEPTH
        and plan.fill_rate >= DEFAULT_SOA_MIN_FILL_RATE
        and plan.estimated_soa_bytes <= plan.memory_budget_bytes
    )
    if soa_ok:
        candidates.append("soa")
    # E3: layer-dedup SoA candidates require the dedup eligibility gate,
    # SoA depth guardrail, AVX2 and float32 (generator constraints).
    if (
        plan.dedup_eligible
        and plan.max_depth <= DEFAULT_SOA_MAX_DEPTH
        and plan.float_type == "float"
        and plan.simd_enabled
        and plan.estimated_dedup_bytes <= plan.memory_budget_bytes
    ):
        candidates.append("soa_dedup")
        candidates.append("soa_dedup_blend")
    if plan.lut_tree_indices:
        selected_ks = {plan.k_values[i] for i in plan.lut_tree_indices}
        padded_fits_budget = plan.padded_simd_lut_bytes <= plan.memory_budget_bytes
        uniform_simd = not plan.traversal_tree_indices and (
            len(selected_ks) <= 1 or padded_fits_budget
        )
        if uniform_simd:
            candidates.append(
                "oblivious_simd" if plan.simd_enabled else "oblivious_scalar"
            )
            if plan.simd_enabled:
                candidates.append("oblivious_simd_blend_regroup")
        candidates.append("oblivious_hybrid")
        if plan.simd_enabled:
            candidates.append("oblivious_hybrid_blend")
            candidates.append("oblivious_hybrid_blend_regroup")
    return candidates


def _generate_candidate_header(
    method: str,
    trees: list[TreeData],
    output_path: Path,
    *,
    float_type: str,
    base_score: float,
    use_strict_lt: bool,
    supports_avx2: bool,
    supports_avx512: bool = False,
    simd_isa: str = "avx2",
) -> None:
    namespace = _BENCH_NAMESPACE
    if method == "branch_free":
        CPPGenerator(
            namespace=namespace,
            float_type=float_type,
            method="branch_free",
            base_score=base_score,
        ).generate(trees, output_path)
    elif method == "soa":
        SoaNoPadGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
        ).generate(trees, output_path)
    elif method == "oblivious_simd":
        ObliviousSimdGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            simd_isa=simd_isa,
        ).generate(trees, output_path)
    elif method == "oblivious_simd_blend_regroup":
        ObliviousSimdGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            feature_mode="blend_regroup",
            simd_isa=simd_isa,
        ).generate(trees, output_path)
    elif method == "oblivious_scalar":
        ObliviousScalarGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
        ).generate(trees, output_path)
    elif method == "oblivious_hybrid":
        ObliviousHybridGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            supports_avx2=supports_avx2,
            supports_avx512=supports_avx512,
            simd_isa=simd_isa,
        ).generate(trees, output_path)
    elif method == "oblivious_hybrid_blend":
        ObliviousHybridGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            supports_avx2=supports_avx2,
            supports_avx512=supports_avx512,
            feature_mode="blend",
            simd_isa=simd_isa,
        ).generate(trees, output_path)
    elif method == "oblivious_hybrid_blend_regroup":
        ObliviousHybridGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            supports_avx2=supports_avx2,
            supports_avx512=supports_avx512,
            feature_mode="blend_regroup",
            simd_isa=simd_isa,
        ).generate(trees, output_path)
    elif method == "soa_dedup":
        SoaDedupGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            feature_mode="gather",
        ).generate(trees, output_path)
    elif method == "soa_dedup_blend":
        SoaDedupGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            feature_mode="blend",
        ).generate(trees, output_path)
    else:
        raise ValueError(f"Unsupported auto benchmark candidate: {method}")


def _make_samples(trees: list[TreeData], n_samples: int) -> np.ndarray:
    n_features = 0
    for tree in trees:
        for fi in tree.split_feature:
            if int(fi) + 1 > n_features:
                n_features = int(fi) + 1
    n_features = max(n_features, 1)
    lo = np.full(n_features, np.inf, dtype=np.float64)
    hi = np.full(n_features, -np.inf, dtype=np.float64)
    for tree in trees:
        for fi, th in zip(tree.split_feature, tree.threshold):
            f = int(fi)
            v = float(th)
            if v < lo[f]:
                lo[f] = v
            if v > hi[f]:
                hi[f] = v
    for f in range(n_features):
        if not np.isfinite(lo[f]) or not np.isfinite(hi[f]):
            lo[f] = -1.0
            hi[f] = 1.0
        elif lo[f] == hi[f]:
            lo[f] -= 0.5
            hi[f] += 0.5
    rng = np.random.default_rng(20261224)
    u = rng.random((n_samples, n_features))
    return (lo + u * (hi - lo)).astype(np.float32)


def _cpp_lit(v: float) -> str:
    s = f"{float(v):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _harness_source(samples: np.ndarray, float_type: str) -> str:
    ctype = "float" if float_type == "float" else "double"
    ns, nf = samples.shape
    flat = ", ".join(_cpp_lit(v) for v in samples.ravel())
    return f"""#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <ctime>
#include <dlfcn.h>
#include <vector>

static constexpr int kNS = {ns};
static constexpr int kNF = {nf};
static const {ctype} kSamples[{ns * nf}] = {{{flat}}};

static inline double now_ns() {{
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e9 + static_cast<double>(ts.tv_nsec);
}}

int main(int argc, char** argv) {{
    if (argc < 3 || (argc - 1) % 2 != 0) return 2;
    for (int a = 1; a < argc; a += 2) {{
        const char* so_path = argv[a];
        const char* name = argv[a + 1];
        void* h = dlopen(so_path, RTLD_NOW);
        if (!h) {{ std::fprintf(stderr, "%s\\n", dlerror()); return 3; }}
        using Fn = {ctype}(*)(const {ctype}*, size_t);
        auto fn = reinterpret_cast<Fn>(dlsym(h, "predict"));
        if (!fn) return 4;
        volatile {ctype} sink = 0;
        for (int w = 0; w < {_BENCH_WARMUP}; ++w) {{
            for (int i = 0; i < kNS; ++i) {{
                sink = fn(&kSamples[i * kNF], kNF);
            }}
        }}
        double reps[{_BENCH_REPS}];
        for (int r = 0; r < {_BENCH_REPS}; ++r) {{
            double t0 = now_ns();
            for (int q = 0; q < {_BENCH_ROUNDS}; ++q) {{
                for (int i = 0; i < kNS; ++i) {{
                    sink = fn(&kSamples[i * kNF], kNF);
                }}
            }}
            double t1 = now_ns();
            reps[r] = (t1 - t0) / static_cast<double>(kNS * {_BENCH_ROUNDS});
        }}
        (void)sink;
        std::sort(reps, reps + {_BENCH_REPS});
        std::printf("%s %.6f\\n", name, reps[{_BENCH_REPS // 2}]);
    }}
    return 0;
}}
"""


def benchmark_candidates(
    trees: list[TreeData],
    candidates: list[str],
    *,
    float_type: str,
    base_score: float,
    use_strict_lt: bool,
    supports_avx2: bool,
    supports_avx512: bool = False,
    simd_isa: str = "avx2",
    compiler: str = "g++",
) -> dict[str, float]:
    """Generate, compile and time candidate predictors on this machine.

    Returns:
        Mapping candidate method -> median ns/sample.
    """
    if shutil.which(compiler) is None:
        raise RuntimeError(
            f"auto method benchmark requires compiler '{compiler}' on PATH; "
            "install a C++ compiler or pass an explicit method="
        )
    samples = _make_samples(trees, _BENCH_SAMPLES)
    ctype = "float" if float_type == "float" else "double"
    bench_root = Path.cwd() / ".var" / "treemodel2cpp-auto-bench"
    bench_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="tm2c_auto_bench_", dir=bench_root
    ) as tmpdir:
        tmp = Path(tmpdir)
        so_paths: list[tuple[str, Path]] = []
        for method in candidates:
            header = tmp / f"{method}.hpp"
            _generate_candidate_header(
                method,
                trees,
                header,
                float_type=float_type,
                base_score=base_score,
                use_strict_lt=use_strict_lt,
                supports_avx2=supports_avx2,
                supports_avx512=supports_avx512,
                simd_isa=simd_isa,
            )
            so_path = tmp / f"{method}.so"
            wrapper = (
                f'#include "{header.resolve()}"\n'
                f'extern "C" {ctype} predict(const {ctype}* fv, size_t n) '
                f"{{ return {_BENCH_NAMESPACE}::predict(fv, n); }}\n"
            )
            flags = [
                compiler,
                "-shared",
                "-fPIC",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-fno-omit-frame-pointer",
            ]
            if supports_avx2:
                flags.append("-mavx2")
            if supports_avx512:
                flags.extend(["-mavx512f", "-mavx512vl"])
            flags += ["-x", "c++", "-o", str(so_path), "-"]
            proc = subprocess.run(
                flags, input=wrapper, capture_output=True, text=True, timeout=300
            )
            if proc.returncode != 0:
                # A candidate generator may not support this float_type/machine
                # (e.g. SoA still emits AVX2 float intrinsics for double).
                # Compile failure is deterministic evidence of infeasibility,
                # not runtime noise: skip it and record the reason.
                # [log-review] warning downgraded from error: expected for
                # pre-existing generator/float_type combinations (e.g. SoA
                # emits AVX2 float intrinsics when float_type=double).
                logger.warning(
                    "Auto benchmark candidate '{}' did not compile for "
                    "float_type={} and was excluded; compiler said: {}",
                    method,
                    float_type,
                    proc.stderr.strip().splitlines()[-1]
                    if proc.stderr
                    else "no stderr",
                )
                continue
            so_paths.append((method, so_path))
        if not so_paths:
            raise RuntimeError(
                "Auto benchmark: all candidate headers failed to compile"
            )
        harness_cpp = tmp / "bench_main.cpp"
        harness = tmp / "bench_main"
        harness_cpp.write_text(_harness_source(samples, float_type))
        comp = subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O2",
                str(harness_cpp),
                "-ldl",
                "-o",
                str(harness),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if comp.returncode != 0:
            raise RuntimeError(
                f"Failed to compile auto benchmark harness:\n{comp.stderr[:2000]}"
            )
        args = [str(harness)]
        for method, so_path in so_paths:
            args.extend([str(so_path), method])
        run = subprocess.run(args, capture_output=True, text=True, timeout=300)
        if run.returncode != 0:
            raise RuntimeError(
                f"Auto benchmark failed (rc={run.returncode}): {run.stderr[:2000]}"
            )
        timings: dict[str, float] = {}
        for line in run.stdout.strip().splitlines():
            parts = line.split()
            if len(parts) == 2:
                timings[parts[0]] = float(parts[1])
    if not timings:
        raise RuntimeError("Auto benchmark produced no timings")
    return timings


def measure_auto_plan(
    plan: AutoPlan,
    trees: list[TreeData],
    *,
    model_key: Any = None,
    base_score: float = 0.0,
    use_strict_lt: bool = False,
    compiler: str = "g++",
) -> tuple[str, dict[str, float]]:
    """Choose the fastest feasible candidate at conversion time.

    Args:
        plan: Static plan (guardrails already applied).
        trees: Parsed trees matching ``plan``.
        model_key: Optional identity fingerprint for memoization.
        base_score: Model base score passed to generators.
        use_strict_lt: Comparison semantics (XGBoost uses strict less-than).
        compiler: C++ compiler executable.

    Returns:
        (selected method, timings ns/sample per candidate).
    """
    candidates = feasible_candidates(plan)
    if len(candidates) == 1:
        return candidates[0], {}
    key = (
        model_key,
        plan.float_type,
        plan.supports_avx2,
        plan.supports_avx512,
        plan.simd_isa,
        tuple(candidates),
    )
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    t0 = time.perf_counter()
    timings = benchmark_candidates(
        trees,
        candidates,
        float_type=plan.float_type,
        base_score=base_score,
        use_strict_lt=use_strict_lt,
        supports_avx2=plan.supports_avx2,
        supports_avx512=plan.supports_avx512,
        simd_isa=plan.simd_isa,
        compiler=compiler,
    )
    best_method = min(timings, key=lambda m: (timings[m], candidates.index(m)))
    logger.info(
        "Auto build-time benchmark ({:.2f}s): {} -> {}",
        time.perf_counter() - t0,
        json.dumps(timings, sort_keys=True),
        best_method,
    )
    if len(_CACHE) >= 64:
        _CACHE.clear()
    _CACHE[key] = (best_method, timings)
    return best_method, timings
