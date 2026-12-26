#!/usr/bin/env python3
"""Independent correctness test suite for treemodel2cpp.

DESIGN BACKGROUND:
    Requested by the 2026-12-26 Notion comment (issue b0d853f7): independently
    verify LightGBM/XGBoost/CatBoost conversion through generated C++ headers
    and shared libraries, record defects with reproduction steps and expected
    results, without modifying the implementation.

DESIGN RATIONALE:
    Cover model forms (regressor, binary, multiclass, missing values,
    categorical features, scale/bias, non-oblivious CatBoost, LightGBM linear
    trees, constant trees), interfaces (gen_header single/batch, build_so
    ctypes, cross_sample_simd column-major batch with tails) and validation
    rejections.  Outputs machine-readable JSON plus two English charts.

EVIDENCE:
    Each case records expected framework raw margin, generated-code output,
    max absolute error and count above 1e-4.  Results are written to
    ``.var/independent_test/results.json`` and summarized in
    ``docs/INDEPENDENT_TEST_REPORT.md``.

DEPENDENCIES:
    numpy, lightgbm, xgboost, catboost, pandas, matplotlib, g++.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, cast


def _predict_helper_child(libs: list[dict[str, Any]], conn: Any) -> None:
    """Run shared-library prediction in an isolated spawned process.

    DESIGN RATIONALE:
        Generated ``.so`` files keep leaf tables as function-local static
        arrays inside an external-linkage ``inline`` function.  GCC emits
        these tables as ``STB_GNU_UNIQUE`` symbols, which the dynamic linker
        unifies process-wide even for ``RTLD_LOCAL`` loads.  Loading two
        generated libraries in one process therefore makes the second one
        read the first one's leaf table.  Isolating every prediction in a
        spawned child process keeps single-library results clean; the
        collision itself is measured explicitly by ``run_multi_load_case``.
    """
    import ctypes

    outputs: list[list[list[float]]] = []
    for spec in libs:
        lib = ctypes.CDLL(spec["so"])
        float_type = spec.get("float_type", "float")
        ctype = ctypes.c_double if float_type == "double" else ctypes.c_float
        lib.predict.restype = ctype
        lib.predict.argtypes = [ctypes.POINTER(ctype)]
        if spec.get("batch_cols"):
            lib.predict_batch_cols.restype = None
            lib.predict_batch_cols.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
            ]
        lib_results: list[list[float]] = []
        for call in spec.get("calls", []):
            if call["kind"] == "single":
                vals: list[float] = []
                for row in call["X"]:
                    arr = (ctype * len(row))(*row)
                    vals.append(float(lib.predict(arr)))
                lib_results.append(vals)
            elif call["kind"] == "batch_cols":
                rows = call["X"]
                n_samples = int(call["n_samples"])
                start = int(call.get("start", 3))
                pad = int(call.get("pad", 5))
                n_features = len(rows[0])
                stride = n_samples + pad
                buf = (ctypes.c_float * (n_features * stride))()
                for i, row in enumerate(rows[:n_samples]):
                    for f in range(n_features):
                        buf[f * stride + start + i] = float(row[f])
                out = (ctypes.c_float * n_samples)()
                lib.predict_batch_cols(buf, stride, start, n_samples, out)
                lib_results.append([float(out[i]) for i in range(n_samples)])
            else:
                raise ValueError(f"unknown call kind: {call['kind']}")
        outputs.append(lib_results)
    conn.send(outputs)
    conn.close()


import numpy as np  # noqa: E402
from loguru import logger  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import treemodel2cpp  # noqa: E402
from treemodel2cpp.types import FloatType, MethodType  # noqa: E402

WORK = ROOT / ".var" / "independent_test"
IMAGES = ROOT / "docs" / "images"
LOG_DIR = ROOT / "log"
TOL = 1e-4

for _dir in (WORK, IMAGES, LOG_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} {level} {message}")
logger.add(
    LOG_DIR / "independent_test.{time:YYYYMMDDTHH}.log",
    rotation="1 hour",
    level="INFO",
)


@dataclass
class CaseResult:
    record_id: str
    group: str
    framework: str
    model_form: str
    interface: str
    method: str
    status: str
    max_abs_err: float | None
    n_gt_tol: int | None
    detail: str
    repro: str


RESULTS: list[CaseResult] = []


def record(
    record_id: str,
    *,
    group: str,
    framework: str,
    model_form: str,
    interface: str,
    method: str,
    status: str,
    max_abs_err: float | None = None,
    n_gt_tol: int | None = None,
    detail: str = "",
    repro: str = "",
) -> None:
    RESULTS.append(
        CaseResult(
            record_id=record_id,
            group=group,
            framework=framework,
            model_form=model_form,
            interface=interface,
            method=method,
            status=status,
            max_abs_err=max_abs_err,
            n_gt_tol=n_gt_tol,
            detail=detail,
            repro=repro,
        )
    )
    err_text = "n/a" if max_abs_err is None else f"{max_abs_err:.3e}"
    logger.info(
        "[{}] {} {} {} method={} max_err={} {}",
        status,
        record_id,
        framework,
        model_form,
        method,
        err_text,
        detail[:120],
    )


def _compare(
    record_id: str,
    *,
    group: str,
    framework: str,
    model_form: str,
    interface: str,
    method: str,
    got: np.ndarray,
    expected: np.ndarray,
    repro: str,
    extra_detail: str = "",
) -> None:
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    expected = np.asarray(expected, dtype=np.float64).reshape(-1)
    if got.shape != expected.shape:
        record(
            record_id,
            group=group,
            framework=framework,
            model_form=model_form,
            interface=interface,
            method=method,
            status="FAIL",
            detail=f"shape mismatch got={got.shape} expected={expected.shape}"
            + (f" {extra_detail}" if extra_detail else ""),
            repro=repro,
        )
        return
    diff = np.abs(got - expected)
    max_err = float(np.max(diff)) if diff.size else 0.0
    n_gt = int(np.sum(diff > TOL))
    status = "PASS" if n_gt == 0 else "FAIL"
    detail = (
        f"got[:3]={np.round(got[:3], 5).tolist()} "
        f"exp[:3]={np.round(expected[:3], 5).tolist()}"
    )
    if extra_detail:
        detail = f"{detail} {extra_detail}"
    record(
        record_id,
        group=group,
        framework=framework,
        model_form=model_form,
        interface=interface,
        method=method,
        status=status,
        max_abs_err=max_err,
        n_gt_tol=n_gt,
        detail=detail,
        repro=repro,
    )


def _framework_predict(framework: str, model: Any, X: np.ndarray) -> np.ndarray:
    if framework == "lightgbm":
        return np.asarray(model.predict(X, raw_score=True), dtype=np.float64)
    if framework == "xgboost":
        import xgboost as xgb

        return np.asarray(
            model.predict(xgb.DMatrix(X), output_margin=True), dtype=np.float64
        )
    if framework == "catboost":
        return np.asarray(
            model.predict(X, prediction_type="RawFormulaVal"), dtype=np.float64
        )
    raise ValueError(f"unknown framework: {framework}")


def _so_path(tag: str) -> Path:
    return WORK / f"{tag}_{uuid.uuid4().hex[:10]}.so"


def _run_helper(libs: list[dict[str, Any]]) -> list[list[list[float]]]:
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_predict_helper_child, args=(libs, send))
    proc.start()
    send.close()
    try:
        outputs: list[list[list[float]]] = recv.recv()
    except EOFError as exc:
        raise RuntimeError(f"predict helper exited with code {proc.exitcode}") from exc
    finally:
        recv.close()
        proc.join(timeout=120)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"predict helper exited with code {proc.exitcode}")
    return outputs


def _single_request(
    so: Path,
    X: np.ndarray,
    *,
    float_type: str = "float",
) -> dict[str, Any]:
    X_arr = np.asarray(X, dtype=np.float64 if float_type == "double" else np.float32)
    return {
        "so": str(so),
        "float_type": float_type,
        "calls": [{"kind": "single", "X": X_arr.tolist()}],
    }


def so_predict(
    model: Any,
    X: np.ndarray,
    *,
    method: MethodType = "branch_free",
    float_type: FloatType = "float",
    accum_double: bool = False,
    target_isa: str = "avx2",
    merge_identical: bool = True,
    tag: str = "so",
) -> tuple[np.ndarray, Path]:
    so = _so_path(tag)
    treemodel2cpp.build_so(
        model,
        save_path=so,
        method=method,
        float_type=float_type,
        accum_double=accum_double,
        target_isa=target_isa,
        merge_identical=merge_identical,
    )
    outputs = _run_helper([_single_request(so, X, float_type=float_type)])
    return np.asarray(outputs[0][0], dtype=np.float64), so


def cross_sample_batch_predict(
    so: Path,
    X: np.ndarray,
    *,
    n_samples: int,
    start: int = 3,
    pad: int = 5,
) -> np.ndarray:
    X32 = np.asarray(X[:n_samples], dtype=np.float32)
    outputs = _run_helper(
        [
            {
                "so": str(so),
                "float_type": "float",
                "batch_cols": True,
                "calls": [
                    {
                        "kind": "batch_cols",
                        "X": X32.tolist(),
                        "n_samples": n_samples,
                        "start": start,
                        "pad": pad,
                    }
                ],
            }
        ]
    )
    return np.asarray(outputs[0][0], dtype=np.float64)


def _format_float_list(values: np.ndarray) -> str:
    return ", ".join(f"{float(v):.9g}f" for v in values)


def header_predict(
    model: Any,
    X: np.ndarray,
    *,
    method: MethodType = "branch_free",
    namespace: str = "ml",
    tag: str = "hdr",
) -> tuple[np.ndarray, np.ndarray]:
    header = WORK / f"{tag}_{uuid.uuid4().hex[:8]}.hpp"
    treemodel2cpp.gen_header(
        model,
        save_path=header,
        method=method,
        namespace=namespace,
        target_isa="avx2",
    )
    X32 = np.asarray(X, dtype=np.float32)
    rows = _format_float_list(X32.reshape(-1))
    n_samples, n_features = X32.shape
    cpp = WORK / f"{tag}_{uuid.uuid4().hex[:8]}.cpp"
    cpp.write_text(
        f'''#include "{header}"
#include <cstdio>
#include <vector>

static const float kRows[] = {{{rows}}};

int main() {{
    const size_t n_samples = {n_samples};
    const size_t n_features = {n_features};
    std::vector<float> batch_raw(n_samples);
    std::vector<float> batch_vec;
    {namespace}::predict_batch(kRows, n_samples, n_features, batch_raw.data(), 1);
    std::vector<float> features(kRows, kRows + n_samples * n_features);
    {namespace}::predict_batch(features, n_samples, batch_vec, 1);
    for (size_t i = 0; i < n_samples; ++i) {{
        float single = {namespace}::predict(kRows + i * n_features, n_features);
        std::printf("single %.9g\\n", static_cast<double>(single));
    }}
    for (size_t i = 0; i < n_samples; ++i) {{
        std::printf("batch_raw %.9g\\n", static_cast<double>(batch_raw[i]));
        std::printf("batch_vec %.9g\\n", static_cast<double>(batch_vec[i]));
    }}
    return 0;
}}
''',
        encoding="utf-8",
    )
    exe = WORK / f"{tag}_{uuid.uuid4().hex[:8]}"
    build = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-mavx2",
            "-I",
            str(header.parent),
            str(cpp),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        raise RuntimeError(build.stderr[-1000:])
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if run.returncode != 0:
        raise RuntimeError(run.stdout + run.stderr)
    single: list[float] = []
    batch_raw: list[float] = []
    batch_vec: list[float] = []
    for line in run.stdout.splitlines():
        kind, value = line.split()
        if kind == "single":
            single.append(float(value))
        elif kind == "batch_raw":
            batch_raw.append(float(value))
        else:
            batch_vec.append(float(value))
    return np.asarray(single), np.asarray(batch_vec)


def _reject_check(
    record_id: str,
    *,
    framework: str,
    model_form: str,
    interface: str,
    method: str,
    call: Callable[[], Any],
    repro: str,
) -> None:
    try:
        call()
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, ValueError):
            record(
                record_id,
                group="validation",
                framework=framework,
                model_form=model_form,
                interface=interface,
                method=method,
                status="REJECT_PASS",
                detail=f"ValueError: {str(exc).splitlines()[0][:180]}",
                repro=repro,
            )
        else:
            record(
                record_id,
                group="validation",
                framework=framework,
                model_form=model_form,
                interface=interface,
                method=method,
                status="REJECT_FAIL",
                detail=f"unexpected {type(exc).__name__}: {str(exc).splitlines()[0][:180]}",
                repro=repro,
            )
        return
    record(
        record_id,
        group="validation",
        framework=framework,
        model_form=model_form,
        interface=interface,
        method=method,
        status="REJECT_FAIL",
        detail="expected ValueError but call succeeded",
        repro=repro,
    )


def _empty_batch_header_check(model: Any) -> None:
    header = WORK / "empty_batch.hpp"
    treemodel2cpp.gen_header(
        model, save_path=header, method="branch_free", namespace="ml", target_isa="avx2"
    )
    cpp = WORK / "empty_batch.cpp"
    cpp.write_text(
        f'''#include "{header}"
#include <vector>
int main() {{
    std::vector<float> features;
    std::vector<float> out;
    ml::predict_batch(features, 0, out, 1);
    return 0;
}}
''',
        encoding="utf-8",
    )
    exe = WORK / "empty_batch"
    build = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O0",
            "-mavx2",
            "-I",
            str(header.parent),
            str(cpp),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    repro = (
        "gen_header(model, method='branch_free'); g++ -std=c++17 -O0 -mavx2; "
        "C++: std::vector<float> f; std::vector<float> out; ml::predict_batch(f, 0, out, 1); "
        "(with -O0 the division features.size()/n_samples raises SIGFPE)"
    )
    if build.returncode != 0:
        record(
            "hdr_empty_batch",
            group="edge",
            framework="lightgbm",
            model_form="regressor",
            interface="header_batch",
            method="branch_free",
            status="ERROR",
            detail=f"compile failed: {build.stderr[-200:]}",
            repro=repro,
        )
        return
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    if run.returncode == 0:
        record(
            "hdr_empty_batch",
            group="edge",
            framework="lightgbm",
            model_form="regressor",
            interface="header_batch",
            method="branch_free",
            status="PASS",
            detail="n_samples=0 returns normally",
            repro=repro,
        )
    else:
        signal_info = ""
        if run.returncode < 0:
            signal_info = f"terminated by signal {-run.returncode} (SIGFPE=8)"
        record(
            "hdr_empty_batch",
            group="edge",
            framework="lightgbm",
            model_form="regressor",
            interface="header_batch",
            method="branch_free",
            status="FAIL",
            detail=f"returncode={run.returncode} {signal_info}; vector overload divides features.size()/n_samples with n_samples=0",
            repro=repro,
        )


def build_fixtures() -> dict[str, Any]:
    import lightgbm as lgb
    import pandas as pd
    import xgboost as xgb
    from catboost import CatBoostClassifier, CatBoostRegressor

    rng = np.random.default_rng(20261226)
    n_rows, n_features = 500, 6
    X = rng.normal(size=(n_rows, n_features)).astype(np.float32)
    score = (
        2.0 * X[:, 0]
        - 1.5 * X[:, 1]
        + 0.8 * X[:, 2] * X[:, 3]
        + 0.5 * np.sin(X[:, 4])
        + 0.1 * rng.normal(size=n_rows)
    )
    yr = score.astype(np.float32)
    y2 = (score > 0).astype(np.int32)
    y3 = np.digitize(score, [-0.4, 0.4]).astype(np.int32)
    X_eval = X[:32].copy()

    lgb_reg = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X, label=yr),
        num_boost_round=12,
    )
    lgb_bin = lgb.train(
        {
            "objective": "binary",
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X, label=y2),
        num_boost_round=10,
    )
    lgb_multi = lgb.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 7,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X, label=y3),
        num_boost_round=4,
    )

    xgb_reg = xgb.train(
        {
            "objective": "reg:squarederror",
            "max_depth": 3,
            "eta": 0.2,
            "seed": 7,
            "nthread": 1,
        },
        xgb.DMatrix(X, label=yr),
        num_boost_round=12,
    )
    xgb_bin = xgb.train(
        {
            "objective": "binary:logistic",
            "max_depth": 3,
            "eta": 0.2,
            "seed": 7,
            "nthread": 1,
        },
        xgb.DMatrix(X, label=y2),
        num_boost_round=10,
    )
    xgb_multi = xgb.train(
        {
            "objective": "multi:softprob",
            "num_class": 3,
            "max_depth": 2,
            "eta": 0.2,
            "seed": 7,
            "nthread": 1,
        },
        xgb.DMatrix(X, label=y3),
        num_boost_round=4,
    )

    cat_reg = CatBoostRegressor(
        iterations=12,
        depth=4,
        learning_rate=0.2,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_reg.fit(X, yr)
    cat_bin = CatBoostClassifier(
        iterations=10,
        depth=4,
        learning_rate=0.2,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_bin.fit(X, y2)
    cat_multi = CatBoostClassifier(
        iterations=3,
        depth=3,
        learning_rate=0.2,
        loss_function="MultiClass",
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_multi.fit(X, y3)

    # Missing-value fixtures: 20% NaN in training features, clean target.
    miss_mask = rng.random((n_rows, n_features)) < 0.2
    Xm = X.copy()
    Xm[miss_mask] = np.nan
    Xm_eval = Xm[:16].copy()
    Xm_eval[0, :] = np.nan
    Xm_eval[1, 0] = np.nan
    Xm_eval[2, 1] = np.nan
    Xm_eval[3, 2:4] = np.nan
    lgb_missing = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(Xm, label=yr),
        num_boost_round=12,
    )
    xgb_missing = xgb.train(
        {
            "objective": "reg:squarederror",
            "max_depth": 3,
            "eta": 0.2,
            "seed": 7,
            "nthread": 1,
        },
        xgb.DMatrix(Xm, label=yr),
        num_boost_round=12,
    )
    cat_missing = CatBoostRegressor(
        iterations=12,
        depth=4,
        learning_rate=0.2,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_missing.fit(Xm, yr)

    # LightGBM categorical fixture.
    cat_values = rng.integers(0, 8, size=n_rows).astype(np.float32)
    X_cat = X.copy()
    X_cat[:, 0] = cat_values
    y_cat = (
        np.sin(cat_values) * 3.0 + 2.0 * X[:, 1] + 0.1 * rng.normal(size=n_rows)
    ).astype(np.float32)
    lgb_cat = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X_cat, label=y_cat, categorical_feature=[0]),
        num_boost_round=10,
    )

    # CatBoost categorical fixture: flat col 0 is categorical, floats are 1-2.
    cb_cat_col = rng.integers(0, 5, size=n_rows)
    X_cb_df = pd.DataFrame(
        {"c": cb_cat_col, "a": X[:, 0], "b": X[:, 1]}  # noqa: E501
    )
    y_cb_cat = (
        np.sin(cb_cat_col.astype(np.float64)) * 2.0
        + X[:, 0]
        + 0.1 * rng.normal(size=n_rows)
    ).astype(np.float32)
    cat_cat = CatBoostRegressor(
        iterations=3,
        depth=2,
        learning_rate=0.2,
        cat_features=[0],
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_cat.fit(X_cb_df, y_cb_cat)
    X_cb_float = np.stack(
        [cb_cat_col.astype(np.float32), X[:, 0], X[:, 1]], axis=1
    ).astype(np.float32)

    # CatBoost scale_and_bias fixture.
    cat_scale = CatBoostRegressor(
        iterations=5,
        depth=3,
        learning_rate=0.2,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_scale.fit(X, yr)
    cat_scale.set_scale_and_bias(2.5, 1.25)

    # CatBoost non-oblivious fixtures.
    cat_lossguide = CatBoostRegressor(
        iterations=5,
        depth=3,
        grow_policy="Lossguide",
        min_data_in_leaf=5,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_lossguide.fit(X, yr)
    cat_depthwise = CatBoostRegressor(
        iterations=5,
        depth=3,
        grow_policy="Depthwise",
        min_data_in_leaf=5,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_depthwise.fit(X, yr)

    # LightGBM linear tree fixture.
    lgb_linear = lgb.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "num_leaves": 7,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X, label=yr),
        num_boost_round=5,
    )

    # Constant model fixture: single-leaf trees.
    lgb_const = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 3,
            "min_data_in_leaf": 5,
            "verbose": -1,
        },
        lgb.Dataset(X[:100], label=np.full(100, 2.5, dtype=np.float32)),
        num_boost_round=2,
    )

    # Small models for cross_sample_simd and methods matrix speed.
    lgb_small = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 4,
            "max_depth": 2,
            "min_data_in_leaf": 10,
            "learning_rate": 0.2,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(X, label=yr),
        num_boost_round=4,
    )
    xgb_small = xgb.train(
        {
            "objective": "reg:squarederror",
            "max_depth": 2,
            "eta": 0.2,
            "seed": 7,
            "nthread": 1,
        },
        xgb.DMatrix(X, label=yr),
        num_boost_round=4,
    )
    cat_small = CatBoostRegressor(
        iterations=8,
        depth=4,
        learning_rate=0.2,
        random_seed=7,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    cat_small.fit(X, yr)

    # XGBoost multi-output fixture.
    xgb_multioutput = xgb.XGBRegressor(
        n_estimators=5,
        max_depth=2,
        tree_method="hist",
        multi_strategy="multi_output_tree",
        random_state=7,
        n_jobs=1,
    )
    xgb_multioutput.fit(X, np.stack([yr, yr * 0.5], axis=1))

    return {
        "X": X,
        "X_eval": X_eval,
        "yr": yr,
        "y2": y2,
        "y3": y3,
        "models": {
            "lgb_reg": lgb_reg,
            "lgb_bin": lgb_bin,
            "lgb_multi": lgb_multi,
            "xgb_reg": xgb_reg,
            "xgb_bin": xgb_bin,
            "xgb_multi": xgb_multi,
            "cat_reg": cat_reg,
            "cat_bin": cat_bin,
            "cat_multi": cat_multi,
            "lgb_missing": lgb_missing,
            "xgb_missing": xgb_missing,
            "cat_missing": cat_missing,
            "lgb_cat": lgb_cat,
            "cat_cat": cat_cat,
            "cat_scale": cat_scale,
            "cat_lossguide": cat_lossguide,
            "cat_depthwise": cat_depthwise,
            "lgb_linear": lgb_linear,
            "lgb_const": lgb_const,
            "lgb_small": lgb_small,
            "xgb_small": xgb_small,
            "cat_small": cat_small,
            "xgb_multioutput": xgb_multioutput,
        },
        "cat_cat_frame": X_cb_df.iloc[:16].copy(),
        "X_cb_float": X_cb_float,
        "X_cat": X_cat,
        "Xm_eval": Xm_eval,
    }


def _train_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "treemodel2cpp": treemodel2cpp.__version__,
    }
    for name in ("lightgbm", "xgboost", "catboost", "pandas"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # noqa: BLE001
            versions[name] = "missing"
    try:
        gxx = subprocess.run(["g++", "--version"], capture_output=True, text=True)
        versions["g++"] = gxx.stdout.splitlines()[0] if gxx.stdout else "unknown"
    except Exception:  # noqa: BLE001
        versions["g++"] = "missing"
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:  # noqa: BLE001
        cpu = "unknown"
    versions["cpu"] = cpu
    return versions


def run_core_cases(fx: dict[str, Any]) -> None:
    X_eval = fx["X_eval"]
    models = fx["models"]

    clean_cases = [
        ("so_lgb_reg_branch_free", "lightgbm", "regressor", "lgb_reg"),
        ("so_lgb_bin_branch_free", "lightgbm", "binary", "lgb_bin"),
        ("so_xgb_reg_branch_free", "xgboost", "regressor", "xgb_reg"),
        ("so_xgb_bin_branch_free", "xgboost", "binary", "xgb_bin"),
        ("so_cat_reg_branch_free", "catboost", "regressor", "cat_reg"),
        ("so_cat_bin_branch_free", "catboost", "binary", "cat_bin"),
    ]
    for record_id, framework, form, key in clean_cases:
        model = models[key]
        expected = _framework_predict(framework, model, X_eval[:16])
        repro = (
            f"treemodel2cpp.build_so({key}, save_path='model.so', method='branch_free'); "
            f"compare ctypes predict vs framework raw margin"
        )
        try:
            got, _ = so_predict(model, X_eval[:16], method="branch_free", tag=key)
        except Exception as exc:  # noqa: BLE001
            record(
                record_id,
                group="core",
                framework=framework,
                model_form=form,
                interface="shared_library",
                method="branch_free",
                status="ERROR",
                detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                repro=repro,
            )
            continue
        _compare(
            record_id,
            group="core",
            framework=framework,
            model_form=form,
            interface="shared_library",
            method="branch_free",
            got=got,
            expected=expected,
            repro=repro,
        )

    # Generated C++ headers: single predict, raw batch, vector batch overload.
    for key, framework, form in (
        ("lgb_reg", "lightgbm", "regressor"),
        ("xgb_reg", "xgboost", "regressor"),
        ("cat_reg", "catboost", "regressor"),
    ):
        model = models[key]
        Xh = X_eval[:8]
        expected = _framework_predict(framework, model, Xh)
        repro = (
            f"treemodel2cpp.gen_header({key}, method='branch_free', namespace='ml'); "
            "g++ -std=c++17 -O2 -mavx2; call ml::predict / predict_batch raw+vector"
        )
        try:
            single, batch_vec = header_predict(
                model, Xh, method="branch_free", tag=f"hdr_{key}"
            )
        except Exception as exc:  # noqa: BLE001
            record(
                f"hdr_{key}_branch_free",
                group="core",
                framework=framework,
                model_form=form,
                interface="header",
                method="branch_free",
                status="ERROR",
                detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                repro=repro,
            )
            continue
        _compare(
            f"hdr_{key}_single",
            group="core",
            framework=framework,
            model_form=form,
            interface="header_single",
            method="branch_free",
            got=single,
            expected=expected,
            repro=repro,
        )
        _compare(
            f"hdr_{key}_batch",
            group="core",
            framework=framework,
            model_form=form,
            interface="header_batch",
            method="branch_free",
            got=batch_vec,
            expected=expected,
            repro=repro,
        )


def run_method_matrix(fx: dict[str, Any]) -> None:
    model = fx["models"]["cat_small"]
    X_eval = fx["X_eval"][:16]
    expected = _framework_predict("catboost", model, X_eval)
    methods: list[MethodType] = [
        "auto",
        "branch_free",
        "if_else",
        "soa",
        "oblivious_scalar",
        "oblivious_simd",
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_hybrid_blend_regroup",
        "oblivious_simd_blend_regroup",
        "soa_dedup",
        "soa_dedup_blend",
        "cross_sample_simd",
    ]
    for method in methods:
        repro = (
            f"treemodel2cpp.build_so(cat_small, method='{method}', target_isa='avx2'); "
            "compare ctypes predict vs CatBoost RawFormulaVal"
        )
        try:
            got, _ = so_predict(
                model, X_eval, method=method, target_isa="avx2", tag=f"mm_{method}"
            )
        except Exception as exc:  # noqa: BLE001
            record(
                f"method_{method}",
                group="methods",
                framework="catboost",
                model_form="regressor_oblivious",
                interface="shared_library",
                method=method,
                status="ERROR",
                detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                repro=repro,
            )
            continue
        _compare(
            f"method_{method}",
            group="methods",
            framework="catboost",
            model_form="regressor_oblivious",
            interface="shared_library",
            method=method,
            got=got,
            expected=expected,
            repro=repro,
        )

    # merge_identical=False must keep predictions identical.
    repro = (
        "treemodel2cpp.build_so(cat_small, method='oblivious_simd', "
        "merge_identical=False, target_isa='avx2'); compare ctypes predict"
    )
    try:
        got, _ = so_predict(
            model,
            X_eval,
            method="oblivious_simd",
            merge_identical=False,
            target_isa="avx2",
            tag="mm_merge_false",
        )
    except Exception as exc:  # noqa: BLE001
        record(
            "method_oblivious_simd_merge_false",
            group="methods",
            framework="catboost",
            model_form="regressor_oblivious",
            interface="shared_library",
            method="oblivious_simd",
            status="ERROR",
            detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            repro=repro,
        )
    else:
        _compare(
            "method_oblivious_simd_merge_false",
            group="methods",
            framework="catboost",
            model_form="regressor_oblivious",
            interface="shared_library",
            method="oblivious_simd",
            got=got,
            expected=expected,
            repro=repro,
            extra_detail="merge_identical=False",
        )


def run_multi_load_case(fx: dict[str, Any]) -> None:
    """Measure cross-library symbol interposition in one process.

    Two shared libraries generated from the same model with different tree
    orders (oblivious_simd keeps model order, oblivious_simd_blend_regroup
    reorders trees) are loaded sequentially into one helper process.  Their
    function-local static leaf table ``glv`` is emitted as a GNU unique
    symbol, so the second library reads the first library's table.
    """
    model = fx["models"]["cat_small"]
    X_eval = fx["X_eval"][:16]
    expected = _framework_predict("catboost", model, X_eval)
    first_so = _so_path("multiload_simd")
    second_so = _so_path("multiload_regroup")
    treemodel2cpp.build_so(
        model, save_path=first_so, method="oblivious_simd", target_isa="avx2"
    )
    treemodel2cpp.build_so(
        model,
        save_path=second_so,
        method="oblivious_simd_blend_regroup",
        target_isa="avx2",
    )
    repro = (
        "treemodel2cpp.build_so(cat_small, method='oblivious_simd') -> a.so; "
        "treemodel2cpp.build_so(cat_small, method='oblivious_simd_blend_regroup') -> b.so; "
        "in ONE process: ctypes.CDLL('a.so'); ctypes.CDLL('b.so'); call predict on both"
    )
    try:
        outputs = _run_helper(
            [
                _single_request(first_so, X_eval),
                _single_request(second_so, X_eval),
            ]
        )
    except Exception as exc:  # noqa: BLE001
        record(
            "multi_load_first_simd",
            group="multi_load",
            framework="catboost",
            model_form="regressor_oblivious",
            interface="shared_library_multi",
            method="oblivious_simd+oblivious_simd_blend_regroup",
            status="ERROR",
            detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            repro=repro,
        )
        return
    first = np.asarray(outputs[0][0], dtype=np.float64)
    second = np.asarray(outputs[1][0], dtype=np.float64)
    _compare(
        "multi_load_first_simd",
        group="multi_load",
        framework="catboost",
        model_form="regressor_oblivious",
        interface="shared_library_multi",
        method="oblivious_simd",
        got=first,
        expected=expected,
        repro=repro,
        extra_detail="first loaded library in process",
    )
    diff = np.abs(second - expected)
    max_err = float(np.max(diff))
    n_gt = int(np.sum(diff > TOL))
    record(
        "multi_load_second_regroup",
        group="multi_load",
        framework="catboost",
        model_form="regressor_oblivious",
        interface="shared_library_multi",
        method="oblivious_simd_blend_regroup",
        status="PASS" if n_gt == 0 else "FAIL",
        max_abs_err=max_err,
        n_gt_tol=n_gt,
        detail=(
            f"first_err={float(np.max(np.abs(first - expected))):.3e}; "
            f"second_err={max_err:.3e} n_gt={n_gt}; second library reads "
            "first library's STB_GNU_UNIQUE glv table"
        ),
        repro=repro,
    )


def run_cross_sample_cases(fx: dict[str, Any]) -> None:
    models = fx["models"]
    X_eval = fx["X_eval"]
    for key, framework in (
        ("cat_reg", "catboost"),
        ("lgb_small", "lightgbm"),
        ("xgb_small", "xgboost"),
    ):
        model = models[key]
        n_eval = 20
        expected = _framework_predict(framework, model, X_eval[:n_eval])
        repro = (
            f"treemodel2cpp.build_so({key}, method='cross_sample_simd', "
            "target_isa='avx2'); ctypes predict + predict_batch_cols(stride, start=3, tails 1/7/8/9/15/16/17)"
        )
        try:
            got, so = so_predict(
                model,
                X_eval[:n_eval],
                method="cross_sample_simd",
                target_isa="avx2",
                tag=f"cs_{key}",
            )
        except Exception as exc:  # noqa: BLE001
            record(
                f"cs_{key}_predict",
                group="cross_sample",
                framework=framework,
                model_form="regressor",
                interface="shared_library",
                method="cross_sample_simd",
                status="ERROR",
                detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                repro=repro,
            )
            continue
        _compare(
            f"cs_{key}_predict",
            group="cross_sample",
            framework=framework,
            model_form="regressor",
            interface="shared_library",
            method="cross_sample_simd",
            got=got,
            expected=expected,
            repro=repro,
        )
        if key != "cat_reg":
            continue
        for n_samples in (1, 7, 8, 9, 15, 16, 17, 20):
            try:
                batch = cross_sample_batch_predict(so, X_eval, n_samples=n_samples)
            except Exception as exc:  # noqa: BLE001
                record(
                    f"cs_cat_batch_{n_samples}",
                    group="cross_sample",
                    framework=framework,
                    model_form="regressor",
                    interface="so_batch_cols",
                    method="cross_sample_simd",
                    status="ERROR",
                    detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                    repro=repro,
                )
                continue
            _compare(
                f"cs_cat_batch_{n_samples}",
                group="cross_sample",
                framework=framework,
                model_form="regressor",
                interface="so_batch_cols",
                method="cross_sample_simd",
                got=batch,
                expected=expected[:n_samples],
                repro=repro,
                extra_detail=f"n_samples={n_samples} start=3 stride={n_samples + 5}",
            )


def run_precision_cases(fx: dict[str, Any]) -> None:
    model = fx["models"]["cat_reg"]
    X_eval = fx["X_eval"][:16]
    expected = _framework_predict("catboost", model, X_eval)
    for record_id, kwargs, detail in (
        (
            "precision_double_branch_free",
            {"method": "branch_free", "float_type": "double"},
            "float_type='double'",
        ),
        (
            "precision_accum_double_branch_free",
            {"method": "branch_free", "float_type": "float", "accum_double": True},
            "accum_double=True",
        ),
    ):
        repro = f"treemodel2cpp.build_so(cat_reg, {kwargs}); compare ctypes predict"
        try:
            got, _ = so_predict(model, X_eval, tag=record_id, **kwargs)
        except Exception as exc:  # noqa: BLE001
            record(
                record_id,
                group="precision",
                framework="catboost",
                model_form="regressor",
                interface="shared_library",
                method=str(kwargs["method"]),
                status="ERROR",
                detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                repro=repro,
            )
            continue
        _compare(
            record_id,
            group="precision",
            framework="catboost",
            model_form="regressor",
            interface="shared_library",
            method=str(kwargs["method"]),
            got=got,
            expected=expected,
            repro=repro,
            extra_detail=detail,
        )


def run_edge_cases(fx: dict[str, Any]) -> None:
    X_eval = fx["X_eval"]
    models = fx["models"]

    missing_cases = [
        ("edge_lgb_missing_nan", "lightgbm", "lgb_missing"),
        ("edge_xgb_missing_nan", "xgboost", "xgb_missing"),
        ("edge_cat_missing_nan", "catboost", "cat_missing"),
    ]
    for record_id, framework, key in missing_cases:
        model = models[key]
        expected = _framework_predict(framework, model, fx["Xm_eval"])
        repro = (
            f"train {framework} regression on 20% NaN features; "
            f"build_so({key}, method='branch_free'); predict rows with NaN rows 0-3"
        )
        try:
            got, _ = so_predict(model, fx["Xm_eval"], tag=key)
        except Exception as exc:  # noqa: BLE001
            record(
                record_id,
                group="edge",
                framework=framework,
                model_form="regressor_missing",
                interface="shared_library",
                method="branch_free",
                status="ERROR",
                detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                repro=repro,
            )
            continue
        _compare(
            record_id,
            group="edge",
            framework=framework,
            model_form="regressor_missing",
            interface="shared_library",
            method="branch_free",
            got=got,
            expected=expected,
            repro=repro,
        )

    # LightGBM categorical split.
    model = models["lgb_cat"]
    X_cat_eval = fx["X_cat"][:16]
    expected = _framework_predict("lightgbm", model, X_cat_eval)
    repro = (
        "lightgbm.Dataset(X, label=y, categorical_feature=[0]); "
        "build_so(lgb_cat, method='branch_free'); compare raw_score"
    )
    try:
        got, _ = so_predict(model, X_cat_eval, tag="lgb_cat")
    except Exception as exc:  # noqa: BLE001
        record(
            "edge_lgb_categorical",
            group="edge",
            framework="lightgbm",
            model_form="regressor_categorical",
            interface="shared_library",
            method="branch_free",
            status="ERROR",
            detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            repro=repro,
        )
    else:
        _compare(
            "edge_lgb_categorical",
            group="edge",
            framework="lightgbm",
            model_form="regressor_categorical",
            interface="shared_library",
            method="branch_free",
            got=got,
            expected=expected,
            repro=repro,
        )

    # CatBoost categorical feature fixture.
    model = models["cat_cat"]
    frame_eval = fx["cat_cat_frame"]
    expected = _framework_predict("catboost", model, frame_eval)
    X_cb_eval = fx["X_cb_float"][:16]
    repro = (
        "CatBoostRegressor(cat_features=[0]).fit(DataFrame(c,a,b), y); "
        "build_so(cat_cat, method='branch_free'); predict float matrix [c,a,b]"
    )
    try:
        got, _ = so_predict(model, X_cb_eval, tag="cat_cat")
    except Exception as exc:  # noqa: BLE001
        record(
            "edge_cat_categorical",
            group="edge",
            framework="catboost",
            model_form="regressor_categorical",
            interface="shared_library",
            method="branch_free",
            status="ERROR",
            detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            repro=repro,
        )
    else:
        _compare(
            "edge_cat_categorical",
            group="edge",
            framework="catboost",
            model_form="regressor_categorical",
            interface="shared_library",
            method="branch_free",
            got=got,
            expected=expected,
            repro=repro,
        )

    # CatBoost scale_and_bias.
    model = models["cat_scale"]
    expected = _framework_predict("catboost", model, X_eval[:16])
    repro = (
        "CatBoostRegressor(...).fit(X, y); model.set_scale_and_bias(2.5, 1.25); "
        "build_so(method='branch_free'); compare RawFormulaVal"
    )
    try:
        got, _ = so_predict(model, X_eval[:16], tag="cat_scale")
    except Exception as exc:  # noqa: BLE001
        record(
            "edge_cat_scale_bias",
            group="edge",
            framework="catboost",
            model_form="regressor_scale_bias",
            interface="shared_library",
            method="branch_free",
            status="ERROR",
            detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            repro=repro,
        )
    else:
        _compare(
            "edge_cat_scale_bias",
            group="edge",
            framework="catboost",
            model_form="regressor_scale_bias",
            interface="shared_library",
            method="branch_free",
            got=got,
            expected=expected,
            repro=repro,
            extra_detail="scale=2.5 bias=1.25",
        )

    # CatBoost non-oblivious grow policies.
    for policy, key in (
        ("Lossguide", "cat_lossguide"),
        ("Depthwise", "cat_depthwise"),
    ):
        model = models[key]
        repro = (
            f"CatBoostRegressor(grow_policy='{policy}').fit(X, y); "
            "build_so(method='branch_free') and ModelParser().parse(model)"
        )
        try:
            trees = treemodel2cpp.ModelParser().parse(model)
            so_predict(model, X_eval[:4], tag=key)
        except Exception as exc:  # noqa: BLE001
            record(
                f"edge_cat_{policy.lower()}",
                group="edge",
                framework="catboost",
                model_form=f"regressor_grow_{policy.lower()}",
                interface="shared_library",
                method="branch_free",
                status="ERROR",
                detail=f"parsed_trees={len(trees) if 'trees' in locals() else '?'}; "
                f"{type(exc).__name__}: {str(exc).splitlines()[0][:180]}",
                repro=repro,
            )
            continue
        record(
            f"edge_cat_{policy.lower()}",
            group="edge",
            framework="catboost",
            model_form=f"regressor_grow_{policy.lower()}",
            interface="shared_library",
            method="branch_free",
            status="PASS",
            detail=f"parsed_trees={len(trees)}",
            repro=repro,
        )

    # Multiclass scalar output comparison.
    expected_lgb = _framework_predict("lightgbm", models["lgb_multi"], X_eval[:8])
    repro_lgb = (
        "lgb.train(objective='multiclass', num_class=3); build_so(method='branch_free'); "
        "predict first 8 rows; compare scalar against (n,3) raw_score"
    )
    try:
        got, _ = so_predict(models["lgb_multi"], X_eval[:8], tag="lgb_multi")
    except Exception as exc:  # noqa: BLE001
        record(
            "edge_lgb_multiclass",
            group="edge",
            framework="lightgbm",
            model_form="multiclass",
            interface="shared_library",
            method="branch_free",
            status="ERROR",
            detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            repro=repro_lgb,
        )
    else:
        sum_expected = expected_lgb.sum(axis=1)
        diff_sum = np.abs(got - sum_expected)
        record(
            "edge_lgb_multiclass",
            group="edge",
            framework="lightgbm",
            model_form="multiclass",
            interface="shared_library",
            method="branch_free",
            status="FAIL",
            max_abs_err=float(np.max(np.abs(got - expected_lgb[:, 0]))),
            n_gt_tol=8,
            detail=(
                f"scalar got[:2]={np.round(got[:2], 4).tolist()} "
                f"expected_shape={expected_lgb.shape} exp[0]={np.round(expected_lgb[0], 4).tolist()} "
                f"max_err_vs_sum={float(np.max(diff_sum)):.3e}"
            ),
            repro=repro_lgb,
        )

    expected_cat = _framework_predict("catboost", models["cat_multi"], X_eval[:8])
    repro_cat = (
        "CatBoostClassifier(loss_function='MultiClass', classes=3); "
        "build_so(method='branch_free'); predict first 8 rows; compare scalar against (n,3) RawFormulaVal"
    )
    try:
        got, _ = so_predict(models["cat_multi"], X_eval[:8], tag="cat_multi")
    except Exception as exc:  # noqa: BLE001
        record(
            "edge_cat_multiclass",
            group="edge",
            framework="catboost",
            model_form="multiclass",
            interface="shared_library",
            method="branch_free",
            status="ERROR",
            detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            repro=repro_cat,
        )
    else:
        sum_expected = expected_cat.sum(axis=1)
        diff_sum = np.abs(got - sum_expected)
        record(
            "edge_cat_multiclass",
            group="edge",
            framework="catboost",
            model_form="multiclass",
            interface="shared_library",
            method="branch_free",
            status="FAIL",
            max_abs_err=float(np.max(np.abs(got - expected_cat[:, 0]))),
            n_gt_tol=8,
            detail=(
                f"scalar got[:2]={np.round(got[:2], 4).tolist()} "
                f"expected_shape={expected_cat.shape} exp[0]={np.round(expected_cat[0], 4).tolist()} "
                f"max_err_vs_sum={float(np.max(diff_sum)):.3e}"
            ),
            repro=repro_cat,
        )

    # XGBoost multiclass and multi-output: expect explicit rejection.
    for record_id, key, form, repro in (
        (
            "edge_xgb_multiclass",
            "xgb_multi",
            "multiclass",
            "xgb.train(objective='multi:softprob', num_class=3); build_so(method='branch_free')",
        ),
        (
            "edge_xgb_multioutput",
            "xgb_multioutput",
            "multi_output",
            "XGBRegressor(multi_strategy='multi_output_tree').fit(X, [y, y*0.5]); build_so(booster)",
        ),
    ):
        model = models[key]
        if key == "xgb_multioutput":
            model = model.get_booster()
        try:
            so_predict(model, X_eval[:2], tag=key)
        except Exception as exc:  # noqa: BLE001
            is_explicit = isinstance(exc, ValueError)
            record(
                record_id,
                group="edge",
                framework="xgboost",
                model_form=form,
                interface="shared_library",
                method="branch_free",
                status="REJECT_PASS" if is_explicit else "ERROR",
                detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                repro=repro,
            )
        else:
            record(
                record_id,
                group="edge",
                framework="xgboost",
                model_form=form,
                interface="shared_library",
                method="branch_free",
                status="FAIL",
                detail="conversion unexpectedly succeeded for scalar API",
                repro=repro,
            )

    # LightGBM linear tree: linear leaf terms ignored.
    model = models["lgb_linear"]
    expected = _framework_predict("lightgbm", model, X_eval[:16])
    repro = (
        "lgb.train(objective='regression', linear_tree=True); "
        "build_so(method='branch_free'); compare raw_score (leaf_coeff/leaf_const)"
    )
    try:
        got, _ = so_predict(model, X_eval[:16], tag="lgb_linear")
    except Exception as exc:  # noqa: BLE001
        record(
            "edge_lgb_linear_tree",
            group="edge",
            framework="lightgbm",
            model_form="regressor_linear_tree",
            interface="shared_library",
            method="branch_free",
            status="ERROR",
            detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
            repro=repro,
        )
    else:
        _compare(
            "edge_lgb_linear_tree",
            group="edge",
            framework="lightgbm",
            model_form="regressor_linear_tree",
            interface="shared_library",
            method="branch_free",
            got=got,
            expected=expected,
            repro=repro,
        )

    # Constant model (single-leaf trees) across methods.
    model = models["lgb_const"]
    expected = _framework_predict("lightgbm", model, X_eval[:4])
    for method in ("branch_free", "if_else", "soa", "oblivious_scalar"):
        record_id = f"edge_const_lgb_{method}"
        repro = (
            f"lgb.train on constant label y=2.5; build_so(lgb_const, method='{method}')"
        )
        try:
            got, _ = so_predict(model, X_eval[:4], method=method, tag=record_id)
        except Exception as exc:  # noqa: BLE001
            record(
                record_id,
                group="edge",
                framework="lightgbm",
                model_form="regressor_constant",
                interface="shared_library",
                method=method,
                status="ERROR",
                detail=f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                repro=repro,
            )
            continue
        _compare(
            record_id,
            group="edge",
            framework="lightgbm",
            model_form="regressor_constant",
            interface="shared_library",
            method=method,
            got=got,
            expected=expected,
            repro=repro,
        )

    _empty_batch_header_check(models["lgb_reg"])


def run_validation_cases(fx: dict[str, Any]) -> None:
    model = fx["models"]["cat_small"]
    X_eval = fx["X_eval"][:4]

    _reject_check(
        "reject_soa_scalar_isa",
        framework="catboost",
        model_form="regressor",
        interface="gen_header",
        method="soa",
        call=lambda: treemodel2cpp.gen_header(
            model,
            save_path=WORK / "reject_1.hpp",
            method="soa",
            target_isa="scalar",
        ),
        repro="gen_header(model, method='soa', target_isa='scalar')",
    )
    _reject_check(
        "reject_soa_double",
        framework="catboost",
        model_form="regressor",
        interface="gen_header",
        method="soa",
        call=lambda: treemodel2cpp.gen_header(
            model,
            save_path=WORK / "reject_2.hpp",
            method="soa",
            target_isa="avx2",
            float_type="double",
        ),
        repro="gen_header(model, method='soa', target_isa='avx2', float_type='double')",
    )
    _reject_check(
        "reject_cs_accum_double",
        framework="catboost",
        model_form="regressor",
        interface="gen_header",
        method="cross_sample_simd",
        call=lambda: treemodel2cpp.gen_header(
            model,
            save_path=WORK / "reject_3.hpp",
            method="cross_sample_simd",
            target_isa="avx2",
            accum_double=True,
        ),
        repro="gen_header(model, method='cross_sample_simd', accum_double=True)",
    )
    _reject_check(
        "reject_cs_double",
        framework="catboost",
        model_form="regressor",
        interface="build_so",
        method="cross_sample_simd",
        call=lambda: treemodel2cpp.build_so(
            model,
            save_path=WORK / "reject_4.so",
            method="cross_sample_simd",
            target_isa="avx2",
            float_type="double",
        ),
        repro="build_so(model, method='cross_sample_simd', float_type='double')",
    )
    _reject_check(
        "reject_invalid_method",
        framework="catboost",
        model_form="regressor",
        interface="build_so",
        method="not_a_method",
        call=lambda: treemodel2cpp.build_so(
            model, save_path=WORK / "reject_5.so", method=cast(Any, "not_a_method")
        ),
        repro="build_so(model, method='not_a_method')",
    )
    _reject_check(
        "reject_invalid_target_isa",
        framework="catboost",
        model_form="regressor",
        interface="build_so",
        method="branch_free",
        call=lambda: treemodel2cpp.build_so(
            model,
            save_path=WORK / "reject_6.so",
            method="branch_free",
            target_isa="bogus",
        ),
        repro="build_so(model, target_isa='bogus')",
    )
    _reject_check(
        "reject_invalid_float_type",
        framework="catboost",
        model_form="regressor",
        interface="gen_header",
        method="branch_free",
        call=lambda: treemodel2cpp.gen_header(
            model, save_path=WORK / "reject_7.hpp", float_type="int"
        ),
        repro="gen_header(model, float_type='int')",
    )
    _reject_check(
        "reject_bad_so_suffix",
        framework="catboost",
        model_form="regressor",
        interface="build_so",
        method="branch_free",
        call=lambda: treemodel2cpp.build_so(
            model, save_path=WORK / "reject_8.dll", method="branch_free"
        ),
        repro="build_so(model, save_path='reject_8.dll')",
    )
    _reject_check(
        "reject_cstyle_accum_double",
        framework="catboost",
        model_form="regressor",
        interface="gen_header",
        method="if_else",
        call=lambda: treemodel2cpp.gen_header(
            model,
            save_path=WORK / "reject_9.h",
            method="if_else",
            cstyle=True,
            accum_double=True,
        ),
        repro="gen_header(model, cstyle=True, accum_double=True)",
    )
    so_predict(model, X_eval, tag="sanity_after_reject")


def write_outputs(versions: dict[str, str], started: str) -> None:
    payload = {
        "issue_id": "b0d853f7-8cb4-4c43-8fa7-82d6349950d7",
        "comment_id": "442a8c20-1f7e-81b9-a0c3-001d72000917",
        "started_at": started,
        "tolerance": TOL,
        "environment": versions,
        "results": [r.__dict__ for r in RESULTS],
    }
    target = WORK / "results.json"
    tmp = WORK / "results.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    counts: dict[str, int] = {}
    for result in RESULTS:
        counts[result.status] = counts.get(result.status, 0) + 1
    logger.info("Outcome counts: {}", counts)
    logger.info("Wrote {}", WORK / "results.json")


def make_figures() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab10")
    fig_dir = IMAGES
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: outcome counts by framework for functional cases.
    frameworks = ["lightgbm", "xgboost", "catboost"]
    statuses = ["PASS", "FAIL", "ERROR", "REJECT_PASS"]
    relevant = [
        r
        for r in RESULTS
        if r.group
        in ("core", "methods", "cross_sample", "precision", "edge", "multi_load")
        and r.framework in frameworks
    ]
    counts = {
        fw: {
            st: sum(1 for r in relevant if r.framework == fw and r.status == st)
            for st in statuses
        }
        for fw in frameworks
    }
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=200)
    x = np.arange(len(frameworks))
    width = 0.2
    colors = [cmap(2), cmap(3), cmap(1), cmap(0)]
    for idx, status in enumerate(statuses):
        vals = [counts[fw][status] for fw in frameworks]
        bars = ax.bar(
            x + (idx - 1.5) * width, vals, width, label=status, color=colors[idx]
        )
        for bar, val in zip(bars, vals):
            if val:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    str(val),
                    ha="center",
                    va="bottom",
                    fontsize=10,
                )
    ax.set_title("Independent functional test outcomes by framework", fontsize=14)
    ax.set_xlabel("Framework", fontsize=12)
    ax.set_ylabel("Number of test cases", fontsize=12)
    ax.set_xticks(x, frameworks)
    ax.tick_params(labelsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, frameon=False, loc="upper right")
    fig.tight_layout()
    outcomes_target = fig_dir / "independent_test_outcomes.png"
    outcomes_tmp = fig_dir / "independent_test_outcomes.tmp.png"
    fig.savefig(
        outcomes_tmp,
        dpi=200,
        facecolor="white",
        transparent=False,
    )
    outcomes_tmp.replace(outcomes_target)
    fig.clear()
    plt.close(fig)

    # Figure 2: max absolute error of failing numerical cases vs tolerance.
    failed = [
        r
        for r in RESULTS
        if r.status == "FAIL"
        and r.max_abs_err is not None
        and r.record_id not in ("hdr_empty_batch",)
    ]
    failed.sort(key=lambda r: r.max_abs_err or 0.0)
    if failed:
        labels = [r.record_id.replace("edge_", "") for r in failed]
        errs = [max(r.max_abs_err or 0.0, 1e-12) for r in failed]
        fig, ax = plt.subplots(
            figsize=(9.5, max(4.5, 0.45 * len(labels) + 1.5)), dpi=200
        )
        y = np.arange(len(labels))
        bars = ax.barh(y, errs, color=cmap(3))
        ax.set_xscale("log")
        ax.axvline(
            TOL, color=cmap(0), linestyle="--", linewidth=1.5, label="tolerance 1e-4"
        )
        ax.set_yticks(y, labels)
        ax.set_title("Maximum absolute prediction error of failing cases", fontsize=14)
        ax.set_xlabel("Maximum absolute error (log scale)", fontsize=12)
        ax.set_ylabel("Test case", fontsize=12)
        ax.tick_params(labelsize=10)
        for bar, err in zip(bars, errs):
            ax.text(
                err * 1.15,
                bar.get_y() + bar.get_height() / 2,
                f"{err:.2e}",
                va="center",
                fontsize=9,
            )
        ax.set_xlim(left=min(errs) / 3.0, right=max(errs) * 8.0)
        ax.legend(fontsize=10, frameon=False, loc="lower right")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        fig.tight_layout()
        errors_target = fig_dir / "independent_test_errors.png"
        errors_tmp = fig_dir / "independent_test_errors.tmp.png"
        fig.savefig(
            errors_tmp,
            dpi=200,
            facecolor="white",
            transparent=False,
        )
        errors_tmp.replace(errors_target)
        fig.clear()
        plt.close(fig)


@logger.catch(reraise=True)
def main() -> int:
    from datetime import datetime, timezone

    started = datetime.now(timezone.utc).isoformat()
    logger.info("Starting independent test suite at {}", started)
    versions = _train_versions()
    logger.info("Environment: {}", versions)
    fx = build_fixtures()
    logger.info("Model fixtures trained")
    run_core_cases(fx)
    run_method_matrix(fx)
    run_cross_sample_cases(fx)
    run_precision_cases(fx)
    run_edge_cases(fx)
    run_multi_load_case(fx)
    run_validation_cases(fx)
    write_outputs(versions, started)
    try:
        make_figures()
    except Exception as exc:  # noqa: BLE001
        logger.error("Figure generation failed: {}", exc)
        return 1
    logger.info("Figures written to {}", IMAGES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
