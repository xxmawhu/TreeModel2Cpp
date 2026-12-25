#!/usr/bin/env python3
"""Command-line tool to convert tree model to shared library (.so).

Usage:
    python3 model2so.py --modelpath model.joblib --savepath model.so
    python3 model2so.py --modelpath model.joblib --savepath model.so --method soa
    python3 model2so.py --modelpath model.joblib --savepath model.so --compiler /usr/bin/g++-13
    python3 model2so.py --modelpath model.joblib --savepath model.so --std c++20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

import treemodel2cpp
from treemodel2cpp.core.loader import load_model


@logger.catch(reraise=True)
def main() -> None:
    logger.remove()
    logger.add(sys.stderr, format="{message}")
    parser = argparse.ArgumentParser(
        description="Convert tree model (LightGBM/XGBoost/CatBoost) to .so shared library",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python3 model2so.py --modelpath model.joblib --savepath model.so

  # Specify method
  python3 model2so.py --modelpath model.joblib --savepath model.so --method soa
  python3 model2so.py --modelpath model.joblib --savepath model.so --method branch_free

  # Custom compiler
  python3 model2so.py --modelpath model.pkl --savepath model.so --compiler /usr/bin/g++-12

  # Force C++ standard
  python3 model2so.py --modelpath model.joblib --savepath model.so --std c++17

Output:
  Creates a .so file with pure C API: extern "C" float predict(float* fv)
""",
    )
    parser.add_argument(
        "--modelpath",
        type=str,
        required=True,
        help="Path to model file (joblib/pickle format)",
    )
    parser.add_argument(
        "--savepath",
        type=str,
        required=True,
        help="Output .so file path",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=[
            "auto",
            "soa",
            "branch_free",
            "if_else",
            "oblivious_scalar",
            "oblivious_simd",
            "oblivious_hybrid",
            "oblivious_hybrid_blend",
            "oblivious_simd_blend_regroup",
            "oblivious_hybrid_blend_regroup",
            "soa_dedup",
            "soa_dedup_blend",
        ],
        help="Implementation method (default: auto - selects optimal based on model)",
    )
    parser.add_argument(
        "--float_type",
        type=str,
        default="float",
        choices=["float", "double"],
        help="Float type (default: float)",
    )
    parser.add_argument(
        "--compiler",
        type=str,
        default="g++",
        help="Compiler path (default: g++)",
    )
    parser.add_argument(
        "--std",
        type=str,
        default=None,
        help="C++ standard (e.g. c++17, c++20, c++23). Auto-detect if not specified",
    )
    parser.add_argument(
        "--extra_flags",
        type=str,
        nargs="*",
        default=None,
        help="Additional compiler flags",
    )
    parser.add_argument(
        "--target_isa",
        type=str,
        default="auto",
        choices=list(treemodel2cpp.SUPPORTED_TARGET_ISAS),
        help="Target CPU ISA budget (default: auto)",
    )

    args = parser.parse_args()

    model_path = Path(args.modelpath)
    if not model_path.exists():
        logger.error(f"Error: model file not found: {model_path}")
        sys.exit(1)

    save_path = Path(args.savepath)
    if save_path.suffix != ".so":
        logger.error(f"Error: savepath must end with .so: {save_path}")
        sys.exit(1)

    logger.info(f"Loading model from: {model_path}")
    try:
        result = load_model(model_path)
        model = result.model
        logger.info(f"Detected format: {result.loader_name} ({result.framework})")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        sys.exit(1)

    logger.info(f"Model type: {type(model).__module__}.{type(model).__name__}")
    logger.info(
        "Building .so with method={}, compiler={}, target_isa={}",
        args.method,
        args.compiler,
        args.target_isa,
    )

    extra_flags = args.extra_flags or []

    try:
        so_path = treemodel2cpp.build_so(
            model,
            save_path=save_path,
            method=args.method,
            float_type=args.float_type,
            extra_flags=extra_flags,
            compiler=args.compiler,
            std=args.std,
            target_isa=args.target_isa,
        )
        logger.info(f"Success: {so_path}")
        logger.info(f"Size: {so_path.stat().st_size / 1024:.1f} KB")
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
