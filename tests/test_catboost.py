#!/usr/bin/env python3
"""
CatBoost model validation test.

Tests:
1. CatBoost regressor parsing and prediction consistency
2. CatBoost classifier parsing and prediction consistency
"""

from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest
from loguru import logger

import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)
import treemodel2cpp  # noqa: E402

N_FEATURES = 50
N_SAMPLES = 100
N_TREES = 50
MAX_DEPTH = 5
SEED = 42

LOG_DIR = Path(__file__).parent.parent / "log"
LOG_DIR.mkdir(exist_ok=True)


def train_catboost_regressor():
    from catboost import CatBoostRegressor

    np.random.seed(SEED)
    X = np.random.rand(1000, N_FEATURES).astype(np.float32)
    y = np.random.rand(1000).astype(np.float32)

    model = CatBoostRegressor(
        iterations=N_TREES,
        depth=MAX_DEPTH,
        learning_rate=0.1,
        random_seed=SEED,
        verbose=False,
    )
    model.fit(X, y)
    return model, X


def train_catboost_classifier():
    from catboost import CatBoostClassifier

    np.random.seed(SEED)
    X = np.random.rand(1000, N_FEATURES).astype(np.float32)
    y = np.random.randint(0, 2, 1000).astype(np.int32)

    model = CatBoostClassifier(
        iterations=N_TREES,
        depth=MAX_DEPTH,
        learning_rate=0.1,
        random_seed=SEED,
        verbose=False,
    )
    model.fit(X, y)
    return model, X


def generate_test_cpp(
    header_path: Path, samples: np.ndarray, py_results: np.ndarray
) -> str:
    n_samples = samples.shape[0]
    n_features = samples.shape[1]
    samples_flat = samples.flatten()
    samples_str = ", ".join(f"{v:.8f}f" for v in samples_flat)
    py_results_str = ", ".join(f"{v:.8f}f" for v in py_results)

    return f'''
#include "{header_path}"
#include <cmath>
#include <iostream>

static float samples[{n_samples * n_features}] = {{ {samples_str} }};
static float py_results[{n_samples}] = {{ {py_results_str} }};

int main() {{
    float max_err = 0.0f;
    for (int i = 0; i < {n_samples}; i++) {{
        float cpp_result = ml::predict(&samples[i * {n_features}], {n_features});
        float err = std::fabs(cpp_result - py_results[i]);
        if (err > max_err) max_err = err;
    }}
    std::cout << "Max error: " << max_err << std::endl;
    if (max_err > 1e-5f) {{
        std::cerr << "FAILED: Error exceeds 1e-5" << std::endl;
        return 1;
    }}
    std::cout << "PASSED: CatBoost validation successful" << std::endl;
    return 0;
}}
'''


def compile_and_run(cpp_path: Path, tmpdir: Path) -> tuple[bool, str]:
    exe_path = tmpdir / "test"
    result = subprocess.run(
        ["g++", "-std=c++17", "-Os", "-o", str(exe_path), str(cpp_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return False, f"Compile failed: {result.stderr}"

    result = subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)
    return result.returncode == 0, result.stdout


def test_catboost_regressor():
    logger.info("Testing CatBoost Regressor...")

    try:
        model, X = train_catboost_regressor()
    except ImportError:
        pytest.skip("CatBoost not installed")

    py_results = model.predict(X[:N_SAMPLES])

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        header_path = tmpdir / "catboost_reg.hpp"

        treemodel2cpp.gen_header(
            model,
            save_path=str(header_path),
            namespace="ml",
            method="if_else",
            float_type="float",
        )

        cpp_code = generate_test_cpp(header_path, X[:N_SAMPLES], py_results)
        cpp_path = tmpdir / "test.cpp"
        cpp_path.write_text(cpp_code)

        success, output = compile_and_run(cpp_path, tmpdir)
        logger.info(f"CatBoost Regressor: {output.strip()}")
        assert success, f"CatBoost Regressor failed: {output}"


def test_catboost_classifier():
    logger.info("Testing CatBoost Classifier...")

    try:
        model, X = train_catboost_classifier()
    except ImportError:
        pytest.skip("CatBoost not installed")

    py_results = model.predict(X[:N_SAMPLES], prediction_type="RawFormulaVal")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        header_path = tmpdir / "catboost_cls.hpp"

        treemodel2cpp.gen_header(
            model,
            save_path=str(header_path),
            namespace="ml",
            method="if_else",
            float_type="float",
        )

        cpp_code = generate_test_cpp(header_path, X[:N_SAMPLES], py_results)
        cpp_path = tmpdir / "test.cpp"
        cpp_path.write_text(cpp_code)

        success, output = compile_and_run(cpp_path, tmpdir)
        logger.info(f"CatBoost Classifier: {output.strip()}")
        assert success, f"CatBoost Classifier failed: {output}"


def main():
    logger.add(LOG_DIR / "test_catboost.log", rotation="10 MB")

    print("=" * 60)
    print("CatBoost Model Validation Test")
    print("=" * 60)

    results = []

    results.append(("Regressor", test_catboost_regressor()))
    results.append(("Classifier", test_catboost_classifier()))

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "PASSED" if passed else "FAILED"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("All CatBoost tests PASSED!")
    else:
        print("Some CatBoost tests FAILED!")

    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())
