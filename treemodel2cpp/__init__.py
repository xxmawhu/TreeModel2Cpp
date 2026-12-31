from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

from .auto_method import (
    analyze_auto_selection,
    get_compile_hints,
    get_model_stats,
    select_method,
)
from .core.auto_plan import SUPPORTED_TARGET_ISAS, AutoPlan, resolve_target_isa
from .core.generator import Generator
from .core.model_utils import ModelType, detect_model_type, get_n_features
from .core.parser import ModelParser
from .core.tree import (
    ObliviousTreeData,
    TreeData,
    missing_routing_method_ok,
    missing_routing_rejection_message,
)
from .generators.c_generator import CGenerator
from .generators.cpp_generator import CPPGenerator
from .generators.cross_sample_simd_generator import CrossSampleSimdGenerator
from .generators.oblivious_hybrid_generator import ObliviousHybridGenerator
from .generators.oblivious_scalar_generator import ObliviousScalarGenerator
from .generators.oblivious_simd_generator import ObliviousSimdGenerator
from .generators.soa_dedup_generator import SoaDedupGenerator
from .generators.soa_nopad_generator import SoaNoPadGenerator
from .types import FloatType, MethodType

__all__ = [
    "build_so",
    "gen_header",
    "get_model_stats",
    "get_oblivious_k_values",
    "select_method",
    "analyze_auto_selection",
    "AutoPlan",
    "SUPPORTED_TARGET_ISAS",
    "resolve_target_isa",
    "get_compile_hints",
    "TreeData",
    "ObliviousTreeData",
    "ModelParser",
    "Generator",
    "CPPGenerator",
    "CGenerator",
    "CrossSampleSimdGenerator",
    "ObliviousScalarGenerator",
    "ObliviousSimdGenerator",
    "ObliviousHybridGenerator",
    "SoaNoPadGenerator",
    "SoaDedupGenerator",
    "MethodType",
    "FloatType",
]

__version__ = "0.3.2"

SUPPORTED_METHODS = (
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
    "cross_sample_simd",
)
SUPPORTED_FLOAT_TYPES = ("float", "double")


def _validate_model(model: Any) -> None:
    if model is None:
        logger.error("model parameter is None")
        raise TypeError(
            "model parameter cannot be None. "
            "Expected a trained model from LightGBM, XGBoost, or CatBoost."
        )

    try:
        detect_model_type(model)
    except ValueError:
        module = type(model).__module__
        mt = type(model).__name__
        logger.error(f"Unsupported model type: {module}.{mt}")
        raise TypeError(
            f"Unsupported model type: {module}.{mt}. "
            f"Supported types are:\n"
            f"  - lightgbm.Booster\n"
            f"  - xgboost.Booster\n"
            f"  - catboost.CatBoost / CatBoostRegressor / CatBoostClassifier"
        ) from None


def _validate_save_path(save_path: str | Path | None) -> Path:
    if save_path is None:
        raise TypeError(
            "save_path cannot be None. "
            "Expected a string or pathlib.Path object specifying the output file path."
        )

    if not save_path:
        raise ValueError(
            "save_path cannot be empty. "
            "Please provide a valid file path for the generated header."
        )

    path = Path(save_path)

    if not path.suffix:
        raise ValueError(
            f"save_path must include a file extension. "
            f"Got: '{save_path}'. "
            f"Expected: 'model.hpp' or 'model.h'"
        )

    return path


def _validate_method(method: str) -> None:
    if method is None:
        logger.error("method parameter is None")
        raise TypeError(
            f"method cannot be None. Supported methods: {SUPPORTED_METHODS}"
        )

    if not isinstance(method, str):
        logger.error(f"method is not a string: {type(method).__name__}")
        raise TypeError(
            f"method must be a string, got {type(method).__name__}. "
            f"Supported methods: {SUPPORTED_METHODS}"
        )

    if method not in SUPPORTED_METHODS:
        logger.error(f"Invalid method: '{method}'")
        raise ValueError(
            f"Invalid method: '{method}'. "
            f"Supported methods: {SUPPORTED_METHODS}\n"
            f"  - 'auto': Automatically select optimal method (recommended)\n"
            f"  - 'soa': Depth-major SoA with AVX2 float32 (best for large models)\n"
            f"  - 'branch_free': Ternary operators (best for small models)\n"
            f"  - 'if_else': Conditionals (simple, exact)\n"
            f"  - 'oblivious_scalar': LUT lookup (for symmetric trees)\n"
            f"  - 'oblivious_simd': SIMD LUT parallel (8/16-lane per target_isa)\n"
            f"  - 'oblivious_hybrid': per-tree LUT groups + traversal remainder\n"
            f"  - 'oblivious_hybrid_blend': hybrid with pre-broadcast feature supply\n"
            f"  - 'oblivious_simd_blend_regroup': oblivious_simd with pre-broadcast\n"
            f"    blend and feature-affinity regrouping\n"
            f"  - 'oblivious_hybrid_blend_regroup': hybrid blend with per-k\n"
            f"    feature-affinity regrouping\n"
            f"  - 'soa_dedup': layer-condition deduplicated SoA (AVX2 float32)\n"
            f"  - 'soa_dedup_blend': soa_dedup with pre-broadcast feature supply\n"
            f"  - 'cross_sample_simd': cross-sample batch SIMD "
            f"(8-lane AVX2 / 16-lane AVX-512 opt-in)"
        )


def _validate_float_type(float_type: str) -> None:
    if float_type is None:
        raise TypeError(
            f"float_type cannot be None. Supported types: {SUPPORTED_FLOAT_TYPES}"
        )

    if not isinstance(float_type, str):
        raise TypeError(
            f"float_type must be a string, got {type(float_type).__name__}. "
            f"Supported types: {SUPPORTED_FLOAT_TYPES}"
        )

    if float_type not in SUPPORTED_FLOAT_TYPES:
        raise ValueError(
            f"Invalid float_type: '{float_type}'. "
            f"Supported types: {SUPPORTED_FLOAT_TYPES}\n"
            f"  - 'float': 32-bit, recommended for best performance\n"
            f"  - 'double': 64-bit, for higher precision requirements"
        )


def _validate_namespace(namespace: str | None) -> None:
    if namespace is None:
        return

    if not isinstance(namespace, str):
        raise TypeError(
            f"namespace must be a string or None, got {type(namespace).__name__}"
        )

    if not namespace:
        raise ValueError(
            "namespace cannot be an empty string. "
            "Use None to omit the namespace, or provide a valid identifier."
        )

    if not namespace.isidentifier():
        raise ValueError(
            f"namespace must be a valid C++ identifier. "
            f"Got: '{namespace}'. "
            f"Identifiers must start with a letter or underscore and contain only "
            f"alphanumeric characters and underscores."
        )


def _validate_cstyle(cstyle: bool) -> None:
    if cstyle is None:
        raise TypeError(
            "cstyle cannot be None. "
            "Expected a boolean value: True for C-style code, False for C++ style."
        )

    if not isinstance(cstyle, bool):
        raise TypeError(
            f"cstyle must be a boolean, got {type(cstyle).__name__}. "
            f"Use True for C-style code, False for C++ style."
        )


def _validate_group_size(group_size: int | None) -> None:
    """Validate group_size parameter."""
    if group_size is None:
        return

    if not isinstance(group_size, int):
        raise TypeError(
            f"group_size must be an integer or None, got {type(group_size).__name__}"
        )

    if group_size < 0:
        raise ValueError(
            f"group_size must be >= 0, got {group_size}. "
            f"Use 0 for no grouping, or a positive integer for explicit group size."
        )

    if group_size > 1000:
        logger.warning(
            f"group_size={group_size} is very large. "
            f"Consider using smaller values (5-50) for better performance."
        )


_SIMD_REQUIRED_METHODS = (
    "soa",
    "oblivious_simd",
    "oblivious_hybrid_blend",
    "oblivious_simd_blend_regroup",
    "oblivious_hybrid_blend_regroup",
    "soa_dedup",
    "soa_dedup_blend",
    "cross_sample_simd",
)


def _validate_method_target_isa(
    method: str, resolved_isa: str, float_type: str
) -> None:
    """Validate that an explicit method is compatible with the target ISA."""
    if method in _SIMD_REQUIRED_METHODS and resolved_isa == "scalar":
        raise ValueError(
            f"method='{method}' requires a SIMD target_isa; "
            "use target_isa='avx2'/'avx512' or a scalar-compatible method "
            "('branch_free', 'oblivious_scalar', 'oblivious_hybrid')"
        )
    if method in _SIMD_REQUIRED_METHODS and float_type != "float":
        raise ValueError(
            f"method='{method}' requires float_type='float' "
            "(SIMD paths use 32-bit float lanes); use 'oblivious_scalar', "
            "'branch_free' or 'auto'"
        )


def gen_header(
    model: Any,
    *,
    save_path: str | Path,
    namespace: str | None = None,
    cstyle: bool = False,
    float_type: str = "float",
    method: MethodType = "auto",
    group_size: int | None = None,
    accum_double: bool = False,
    target_isa: str = "auto",
    merge_identical: bool = True,
) -> None:
    """Generate C/C++ header file from trained tree model.

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost
        save_path: Output file path (e.g., "model.hpp")
        namespace: C++ namespace or C function prefix
        cstyle: True for C code, False for C++ code
        float_type: "float" or "double"
        method: Implementation method (default: "auto"):
            - "auto": Automatically select optimal method
            - "soa": Depth-major SoA with AVX2 float32 (best for large
              models, depth>=3, trees>=500)
            - "branch_free": Ternary operators (best for small models)
            - "if_else": Conditionals (simple, exact)
            - "oblivious_scalar": LUT lookup (for CatBoost/symmetric trees)
            - "oblivious_simd": SIMD LUT parallel (8/16 lanes per target_isa)
            - "oblivious_hybrid": per-tree LUT groups + traversal remainder
            - "oblivious_hybrid_blend": oblivious_hybrid + pre-broadcast blend
              feature supply
            - "oblivious_simd_blend_regroup": oblivious_simd + pre-broadcast
              blend + feature-affinity regrouping (SIMD float32)
            - "oblivious_hybrid_blend_regroup": oblivious_hybrid + blend +
              per-k feature-affinity regrouping (SIMD float32)
            - "soa_dedup": layer-condition deduplicated SoA (float32)
            - "soa_dedup_blend": soa_dedup + pre-broadcast blend supply
            - "cross_sample_simd": cross-sample batch SIMD (8-lane AVX2 by
              default, 16-lane AVX-512 with target_isa="avx512"); exposes
              predict_batch_cols for column-major batch inference
            - AVX2/float32 required for soa, oblivious_simd*,
              oblivious_hybrid_blend* and soa_dedup*

            Note: "auto" applies computable oblivious LUT criteria
            (per-tree k<=20, cumulative sum(2^k_t * 4) within memory budget,
            AVX2 detection with float32 SIMD only, per-tree mixed representation
            via oblivious_hybrid), then SoA guardrails (depth<=12; for
            depth<=8 the fill-rate lower bound is exempt and padded leaf
            table bytes must fit the budget, otherwise fill_rate>=0.5 and
            estimated read-only bytes within budget), otherwise
            "branch_free".
        group_size: Number of trees per function (None=auto, 0=no grouping, 1-100=explicit)
        accum_double: Accumulate leaf values in double while keeping leaf
            storage at float_type. Reduces float32 summation drift for all
            supported C++ generators; returns double from predict(). Not
            supported with cstyle=True.
        target_isa: Target CPU instruction-set budget (default: "auto"):
            - "auto": detect AVX2 from /proc/cpuinfo and use the 8-lane
              generator (with -march=native, so AVX-512 hosts still get EVEX
              blend lowering); falls back to scalar without AVX2
            - "avx2": 8-lane AVX2 LUT generation (-mavx2)
            - "avx512": explicit 16-lane AVX-512F LUT generation
              (-mavx512f -mavx512vl, float32 only)
            - "scalar": disable SIMD LUT paths in auto selection
        merge_identical: Merge oblivious trees whose split structure
            (feature indices and emitted thresholds) is identical by summing
            their leaf tables elementwise. Reduces evaluated trees for
            symmetric models with duplicate splits; set False to keep the
            original tree count (default: True).

    Raises:
        TypeError: If model is None or unsupported type
        ValueError: If parameters are invalid

    Example:
        >>> # Auto method selection (recommended)
        >>> treemodel2cpp.gen_header(model, save_path="model.hpp")
        >>> # Explicit method
        >>> treemodel2cpp.gen_header(model, save_path="model.hpp", method="soa")
        >>> # Explicit grouping: 10 trees per function
        >>> treemodel2cpp.gen_header(model, save_path="model.hpp",
        >>>                    method="branch_free", group_size=10)
    """
    _validate_model(model)
    _validate_save_path(save_path)
    _validate_method(method)
    _validate_float_type(float_type)
    _validate_namespace(namespace)
    _validate_cstyle(cstyle)
    _validate_group_size(group_size)
    resolved_isa = resolve_target_isa(target_isa)
    supports_avx2 = resolved_isa != "scalar"
    supports_avx512 = resolved_isa == "avx512"

    save_path = Path(save_path)

    # Handle auto method selection
    resolved_method: str = method
    if resolved_method == "auto":
        resolved_method = select_method(
            model,
            float_type=float_type,
            supports_avx2=supports_avx2,
            supports_avx512=supports_avx512,
        )
        logger.info(
            "Auto-selected method: {} (target_isa={})",
            resolved_method,
            resolved_isa,
        )
    _validate_method_target_isa(resolved_method, resolved_isa, float_type)
    generator_isa = (
        "avx512" if resolved_isa == "avx512" and float_type == "float" else "avx2"
    )

    parser = ModelParser()
    trees = parser.parse(model)
    base_score = parser.base_score

    if not trees:
        raise ValueError(
            "No trees found in model. The model may be empty or not properly trained."
        )

    if not missing_routing_method_ok(trees, resolved_method):
        if method == "auto":
            logger.info(
                "Model has NaN missing-value routing; auto falling back from {} "
                "to branch_free",
                resolved_method,
            )
            resolved_method = "branch_free"
        else:
            raise ValueError(missing_routing_rejection_message(trees, resolved_method))

    # Determine comparison operator from model type
    # XGBoost uses strict less-than (<); LightGBM and CatBoost use <=
    use_strict_lt = parser.model_type == ModelType.XGBOOST

    if accum_double and cstyle:
        raise ValueError("accum_double=True is not supported with cstyle=True")
    if resolved_method == "cross_sample_simd" and cstyle:
        raise ValueError("method='cross_sample_simd' is not supported with cstyle=True")
    if resolved_method == "cross_sample_simd" and accum_double:
        raise ValueError(
            "method='cross_sample_simd' does not support accum_double=True; "
            "use method='oblivious_simd' or 'branch_free' for double accumulation"
        )

    if cstyle:
        generator: Generator = CGenerator(
            float_type=float_type,
            namespace=namespace,
            method=resolved_method,  # type: ignore[arg-type]
            base_score=base_score,
        )
    elif resolved_method == "cross_sample_simd":
        generator = CrossSampleSimdGenerator(
            namespace=namespace,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            simd_isa=generator_isa,
        )
    elif resolved_method == "oblivious_scalar":
        generator = ObliviousScalarGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            accum_double=accum_double,
            merge_identical=merge_identical,
        )
    elif resolved_method in ("oblivious_simd", "oblivious_simd_blend_regroup"):
        generator = ObliviousSimdGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            accum_double=accum_double,
            feature_mode=(
                "blend_regroup"
                if resolved_method == "oblivious_simd_blend_regroup"
                else "gather"
            ),
            simd_isa=generator_isa,
            merge_identical=merge_identical,
        )
    elif resolved_method in (
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_hybrid_blend_regroup",
    ):
        hybrid_mode = "gather"
        if resolved_method == "oblivious_hybrid_blend":
            hybrid_mode = "blend"
        elif resolved_method == "oblivious_hybrid_blend_regroup":
            hybrid_mode = "blend_regroup"
        generator = ObliviousHybridGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            accum_double=accum_double,
            supports_avx2=supports_avx2,
            supports_avx512=supports_avx512,
            feature_mode=hybrid_mode,
            simd_isa=generator_isa,
            merge_identical=merge_identical,
        )
    elif resolved_method in ("soa_dedup", "soa_dedup_blend"):
        generator = SoaDedupGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            accum_double=accum_double,
            feature_mode=(
                "blend" if resolved_method == "soa_dedup_blend" else "gather"
            ),
        )
    elif resolved_method == "soa":
        generator = SoaNoPadGenerator(
            namespace=namespace,
            float_type=float_type,
            base_score=base_score,
            use_strict_lt=use_strict_lt,
            accum_double=accum_double,
        )
    else:
        generator = CPPGenerator(
            namespace=namespace,
            float_type=float_type,
            method=resolved_method,  # type: ignore[arg-type]
            group_size=group_size,
            base_score=base_score,
            accum_double=accum_double,
        )

    generator.generate(trees, save_path)

    return None


def get_oblivious_k_values(model: Any) -> list[int]:
    """Get k values for all trees in the model (without performing conversion).

    k = number of unique (feature_id, threshold) pairs in each tree.
    LUT size = 2^k per tree. Oblivious methods require k <= max_k (default 20).

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost

    Returns:
        List of k values, one per tree.

    Raises:
        TypeError: If model is None or unsupported type

    Example:
        >>> k_values = treemodel2cpp.get_oblivious_k_values(model)
        >>> plan = treemodel2cpp.analyze_auto_selection(model)
        >>> print(plan.k_histogram, plan.k_cumulative[12], plan.method)
        >>> treemodel2cpp.gen_header(model, save_path="model.hpp", method="auto")
    """
    _validate_model(model)

    parser = ModelParser()
    trees = parser.parse(model)

    if not trees:
        raise ValueError("No trees found in model.")

    return [tree.get_oblivious_k() for tree in trees]


def build_so(
    model: Any,
    *,
    save_path: str | Path = "model.so",
    method: MethodType = "auto",
    float_type: FloatType = "float",
    extra_flags: list[str] | None = None,
    compiler: str | Path = "g++",
    std: str | None = None,
    accum_double: bool = False,
    target_isa: str = "auto",
    merge_identical: bool = True,
) -> Path:
    """Build shared library (.so) from trained tree model with C API.

    Generates a zero-dependency .so with pure C ABI:
        extern "C" float predict(float* fv)

    Fixed signature, no namespace in the exported symbol.
    Callable from any language via ctypes/dlopen/FFI.

    Auto-detects the best compilation flags for the current platform,
    trying from most optimized to most portable until one compiles.

    Args:
        model: Trained model from LightGBM, XGBoost, or CatBoost
        save_path: Output .so file path (default: "model.so")
        method: Implementation method. Default: "auto" (auto-select optimal).
                Supported: "auto", "soa", "branch_free", "if_else",
                "oblivious_scalar", "oblivious_simd", "oblivious_hybrid",
                "oblivious_hybrid_blend", "oblivious_simd_blend_regroup",
                "oblivious_hybrid_blend_regroup", "soa_dedup",
                "soa_dedup_blend", "cross_sample_simd"
        float_type: "float" or "double" (default: "float")
        extra_flags: Additional compiler flags (optional)
        compiler: Path to g++ executable (default: "g++")
        std: C++ standard to use (e.g., "c++17", "c++20", "c++23").
             Auto-detect highest supported if None.
        accum_double: Accumulate leaf values in double internally; the C ABI
             still returns float_type (single final rounding).
        target_isa: Target CPU instruction-set budget ("auto", "avx2",
             "avx512", or "scalar"). Auto detects AVX2 from /proc/cpuinfo
             (8-lane generator; avx512 is explicit opt-in) and generates +
             compiles the matching LUT path.
        merge_identical: Merge oblivious trees with identical split structure
             by summing leaf tables (default: True).

    Returns:
        Path to the generated .so file

    Raises:
        TypeError: If model is None or unsupported type
        ValueError: If parameters are invalid
        RuntimeError: If compilation fails or compiler not found

    Example:
        >>> import lightgbm as lgb
        >>> import treemodel2cpp
        >>> model = lgb.train(params, train_data, num_boost_round=100)
        >>> # Auto method selection (recommended)
        >>> so_path = treemodel2cpp.build_so(model, save_path="model.so", method="auto")
        >>> # Explicit per-tree hybrid representation
        >>> so_path = treemodel2cpp.build_so(model, save_path="model.so",
        ...                                  method="oblivious_hybrid")
        >>> # Explicit method
        >>> so_path = treemodel2cpp.build_so(model, save_path="model.so", method="soa")
    """
    import subprocess
    import tempfile

    _validate_model(model)
    _validate_method(method)
    _validate_float_type(float_type)
    resolved_isa = resolve_target_isa(target_isa)
    supports_avx2 = resolved_isa != "scalar"
    supports_avx512 = resolved_isa == "avx512"

    # Resolve auto after validating explicit inputs.
    resolved_method: str = method
    if resolved_method == "auto":
        resolved_method = select_method(
            model,
            float_type=float_type,
            supports_avx2=supports_avx2,
            supports_avx512=supports_avx512,
        )
        logger.info(
            "Auto-selected method for build_so: {} (target_isa={})",
            resolved_method,
            resolved_isa,
        )
    _validate_method_target_isa(resolved_method, resolved_isa, float_type)
    supported_for_so = (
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
        "cross_sample_simd",
    )
    if resolved_method not in supported_for_so:
        logger.warning(
            f"build_so() optimized for {supported_for_so}. "
            f"method='{resolved_method}' may have suboptimal performance or fail."
        )

    save_path = Path(save_path)
    if save_path.suffix != ".so":
        raise ValueError(f"save_path must end with .so. Got: '{save_path}'")

    compiler = str(compiler)
    if std:
        std_flag = f"-std={std}"
        logger.info(f"Using specified standard: {std_flag}")
    else:
        std_flag = _detect_cpp_standard(compiler, save_path.parent.resolve())

    n_features = get_n_features(model)

    with tempfile.TemporaryDirectory(dir=save_path.parent.resolve()) as tmpdir:
        header_path = Path(tmpdir) / "model_impl.hpp"
        wrapper_path = Path(tmpdir) / "wrapper.cpp"

        gen_header(
            model,
            save_path=header_path,
            namespace="ml",
            cstyle=False,
            float_type=float_type,
            method=resolved_method,  # type: ignore[arg-type]
            accum_double=accum_double,
            target_isa=resolved_isa,
            merge_identical=merge_identical,
        )

        wrapper_code = _generate_wrapper_cpp(
            float_type, n_features, method=resolved_method
        )
        with open(wrapper_path, "w") as f:
            f.write(wrapper_code)

        # Try compile flag candidates from best to most portable
        static_supported = _check_static_libstdcpp(compiler, save_path.parent.resolve())
        flag_candidates = _get_compile_flag_candidates(
            resolved_method,
            static_supported=static_supported,
            simd_isa=resolved_isa,
        )
        if extra_flags:
            flag_candidates = [c + extra_flags for c in flag_candidates]

        compiled = False
        for flags in flag_candidates:
            cmd = [
                compiler,
                std_flag,
                *flags,
                "-I",
                tmpdir,
                str(wrapper_path),
                "-o",
                str(save_path),
            ]

            logger.info(f"Trying compile flags: {' '.join(flags)}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                logger.info(f"Compilation succeeded with: {' '.join(flags)}")
                compiled = True
                break
            else:
                logger.debug(f"Flags failed, trying next: {result.stderr.strip()}")

        if not compiled:
            raise RuntimeError(
                f"All compilation flag candidates failed for method='{method}'. "
                f"Please check compiler '{compiler}' and generated code."
            )

    logger.info(f"Built shared library: {save_path}")
    return save_path


def _generate_wrapper_cpp(float_type: str, n_features: int, method: str = "") -> str:
    """Generate C++ wrapper with extern C predict function.

    For cross_sample_simd, also expose the column-major batch API so callers
    of the shared library can use the cross-sample vector lanes.
    """
    wrapper = f"""// Generated wrapper for C API
#include "model_impl.hpp"

extern "C" {float_type} predict({float_type}* fv) {{
    return ml::predict(fv, {n_features});
}}
"""
    if method == "cross_sample_simd":
        wrapper += """
extern "C" void predict_batch_cols(
    const float* cols, int stride, int start, int n_samples, float* out) {
    ml::predict_batch_cols(cols, stride, start, n_samples, out);
}
"""
    return wrapper


def _check_static_libstdcpp(compiler: str, tmp_dir: Path | None = None) -> bool:
    """Check if the compiler supports static linking of libstdc++ and libgcc.

    Compiles a trivial C++ program with -static-libstdc++ -static-libgcc.
    Returns True if static linking is available, False otherwise.

    Args:
        compiler: Path to g++ executable

    Returns:
        True if static linking works, False otherwise.
    """
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".cpp", delete=False, dir=tmp_dir
    ) as f:
        f.write("int main(){}\n")
        temp_path = f.name

    try:
        result = subprocess.run(
            [
                compiler,
                "-static-libstdc++",
                "-static-libgcc",
                temp_path,
                "-o",
                "/dev/null",
            ],
            capture_output=True,
            text=True,
        )
        ok = result.returncode == 0
        if ok:
            logger.info("Static linking (libstdc++/libgcc) supported")
        else:
            logger.warning(
                "Static linking not supported (missing libstdc++.a?); "
                "falling back to dynamic linking for .so build"
            )
        return ok
    finally:
        temp_path_obj = __import__("pathlib").Path(temp_path)
        if temp_path_obj.exists():
            temp_path_obj.unlink(missing_ok=True)


def _get_compile_flag_candidates(
    method: str, static_supported: bool = True, simd_isa: str = "avx2"
) -> list[list[str]]:
    """Return ordered list of compile flag candidates, from best to most portable.

    Each candidate is a list of flags. build_so() tries them in order and uses
    the first one that compiles successfully.

    Args:
        method: Implementation method name.
        static_supported: Whether -static-libstdc++ -static-libgcc are available.
                          If False, omits static linking flags.
        simd_isa: Resolved target ISA ("avx2", "avx512", or "scalar"). AVX-512
            candidates add -mavx512f -mavx512vl so generated 16-lane intrinsics
            compile; AVX2 code also benefits from EVEX blend lowering.

    Order:
        1. -march=native + matching ISA (best performance, current CPU only)
        2. -march=x86-64-v3 (AVX2, portable to modern x86-64)
        3. -msse4.2 (portable to virtually all x86-64 since ~2008)
        4. Plain -O3/-Os (maximum compatibility, any x86-64)
    """
    if static_supported:
        base = ["-fPIC", "-shared", "-static-libstdc++", "-static-libgcc"]
    else:
        base = ["-fPIC", "-shared"]
    if simd_isa == "avx512":
        isa_flags = ["-mavx512f", "-mavx512vl"]
    elif simd_isa == "scalar":
        isa_flags = []
    else:
        isa_flags = ["-mavx2"]

    if method in ("soa", "soa_dedup", "soa_dedup_blend"):
        # SOA method benefits from -Ofast for SIMD optimization
        if simd_isa == "avx512":
            opt_levels = [
                [
                    "-Ofast",
                    "-march=native",
                    *isa_flags,
                    "-fno-omit-frame-pointer",
                ],
                ["-Ofast", *isa_flags, "-fno-omit-frame-pointer"],
                ["-O3", *isa_flags, "-fno-omit-frame-pointer"],
            ]
        elif simd_isa == "scalar":
            opt_levels = [
                ["-O3", "-march=native", "-fno-omit-frame-pointer"],
                ["-O3", "-march=x86-64-v3", "-fno-omit-frame-pointer"],
                ["-O3", "-msse4.2", "-fno-omit-frame-pointer"],
                ["-O3", "-fno-omit-frame-pointer"],
            ]
        else:
            opt_levels = [
                ["-Ofast", "-march=native", "-mavx2", "-fno-omit-frame-pointer"],
                ["-O3", "-march=native", "-mavx2", "-fno-omit-frame-pointer"],
                ["-O3", "-march=x86-64-v3", "-fno-omit-frame-pointer"],
                ["-O3", "-msse4.2", "-fno-omit-frame-pointer"],
                ["-O3", "-fno-omit-frame-pointer"],
            ]
    elif method == "branch_free":
        opt_levels = [
            ["-Os", "-march=native", "-fno-omit-frame-pointer"],
            ["-Os", "-march=x86-64-v3", "-fno-omit-frame-pointer"],
            ["-Os", "-msse4.2", "-fno-omit-frame-pointer"],
            ["-Os", "-fno-omit-frame-pointer"],
        ]
    elif method in (
        "oblivious_simd",
        "oblivious_hybrid",
        "oblivious_hybrid_blend",
        "oblivious_simd_blend_regroup",
        "oblivious_hybrid_blend_regroup",
        "cross_sample_simd",
    ):
        if simd_isa == "avx512":
            opt_levels = [
                ["-O3", "-march=native", *isa_flags],
                ["-O3", *isa_flags],
            ]
        elif simd_isa == "scalar":
            opt_levels = [
                ["-O3", "-march=native"],
                ["-O3", "-march=x86-64-v3"],
                ["-O3", "-msse4.2"],
                ["-O3"],
            ]
        else:
            opt_levels = [
                ["-O3", "-march=native", "-mavx2"],
                ["-O3", "-march=x86-64-v3"],
                ["-O3", "-march=native"],
                ["-O3", "-msse4.2"],
                ["-O3"],
            ]
    elif method == "oblivious_scalar":
        opt_levels = [
            ["-O3", "-march=native"],
            ["-O3", "-march=x86-64-v3"],
            ["-O3", "-msse4.2"],
            ["-O3"],
        ]
    else:
        opt_levels = [
            ["-O2", "-march=native"],
            ["-O2", "-march=x86-64-v3"],
            ["-O2", "-msse4.2"],
            ["-O2"],
        ]

    return [base + opt for opt in opt_levels]


def _detect_cpp_standard(compiler: str, tmp_dir: Path | None = None) -> str:
    """Detect the highest C++ standard supported by the compiler.

    Tries C++ standards from newest to oldest, returns the first one
    that the compiler accepts. Uses a temporary file instead of stdin
    to avoid issues in some environments (e.g., remote SSH).

    Args:
        compiler: Path to g++ executable

    Returns:
        Compiler flag string, e.g. "-std=c++23"

    Raises:
        RuntimeError: If compiler not found or no C++ standard works
    """
    import subprocess
    import tempfile
    from pathlib import Path

    standards = ["c++26", "c++23", "c++20", "c++17", "c++14", "c++11"]

    # Use temporary file instead of stdin for better compatibility
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".cpp", delete=False, dir=tmp_dir
    ) as f:
        f.write("int main(){}\n")
        temp_path = f.name

    # Check compiler existence first
    check = subprocess.run(
        [compiler, "--version"],
        capture_output=True,
        text=True,
    )
    version_info = check.stdout.strip() or check.stderr.strip() or "(no output)"

    try:
        for std in standards:
            flag = f"-std={std}"
            result = subprocess.run(
                [compiler, flag, "-fsyntax-only", temp_path],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                logger.info(f"Compiler {compiler}: using {flag}")
                return flag
    finally:
        Path(temp_path).unlink(missing_ok=True)

    raise RuntimeError(
        f"Compiler '{compiler}' does not support any C++ standard from {standards}. "
        f"Compiler version:\n  {version_info}\n"
        f"Possible causes:\n"
        f"  1. '{compiler}' is not g++ (try --compiler /usr/bin/g++)\n"
        f"  2. g++ is too old (need >= 4.8 for c++11)\n"
        f"  3. g++ is not installed (run: sudo yum install gcc-c++)"
    )
