"""
Abstract base class for code generators.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from .tree import TreeData


@dataclass(frozen=True)
class BatchPredictConfig:
    """Configuration for batch predict function generation."""

    func_name: str
    predict_call: str
    type_expr: str
    use_template: bool
    include_vector_overload: bool
    is_static: bool
    has_default_nthreads: bool
    void_nthreads: bool


class Generator(ABC):
    """
    Abstract base class for header code generators.
    """

    @abstractmethod
    def generate(self, trees: list[TreeData], output_path: Path) -> None:
        """
        Generate header file from tree data.

        Args:
            trees: List of TreeData objects.
            output_path: Path to write the generated header file.
        """
        pass

    def _write_file(self, content: str, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)

    def _generate_batch_predict(self, config: BatchPredictConfig) -> str:
        """Generate batch predict function with optional OpenMP support.

        Generates both the raw-pointer overload and optionally the
        std::vector overload based on the provided configuration.

        Args:
            config: Configuration controlling function signature and features.

        Returns:
            Generated C/C++ code string.
        """
        lines: list[str] = []
        t = config.type_expr
        fn = config.func_name
        pc = config.predict_call
        nthreads_default = " = 0" if config.has_default_nthreads else ""
        static = "static " if config.is_static else ""

        lines.append("/**")
        lines.append(" * Batch prediction with optional multi-threading.")
        lines.append(" *")
        lines.append(" * Uses OpenMP for parallel processing when available.")
        lines.append(
            " * Each sample is processed independently, making this thread-safe."
        )
        lines.append(" *")
        lines.append(
            " * @param features Flat array of features [n_samples * n_features]"
        )
        lines.append(" * @param n_samples Number of samples")
        lines.append(" * @param n_features Number of features per sample")
        lines.append(" * @param results Output array for predictions [n_samples]")
        lines.append(
            " * @param n_threads Number of threads (0 = auto, 1 = single-threaded)"
        )
        lines.append(" */")

        if config.use_template:
            lines.append("template <typename T>")

        lines.append(f"{static}inline void {fn}(")
        lines.append(f"    const {t}* features,")
        lines.append("    size_t n_samples,")
        lines.append("    size_t n_features,")
        lines.append(f"    {t}* results,")
        lines.append(f"    int n_threads{nthreads_default}")
        lines.append(") {")

        if config.void_nthreads:
            lines.append("    (void)n_threads;")

        lines.append("    #ifdef _OPENMP")
        lines.append("    int original_num_threads = omp_get_max_threads();")
        lines.append("    if (n_threads > 0) {")
        lines.append("        omp_set_num_threads(n_threads);")
        lines.append("    }")
        lines.append("    #pragma omp parallel for schedule(static)")
        lines.append("    #endif")
        lines.append("    for (size_t i = 0; i < n_samples; i++) {")
        lines.append(
            f"        results[i] = {pc}(features + i * n_features, n_features);"
        )
        lines.append("    }")
        lines.append("    #ifdef _OPENMP")
        lines.append("    omp_set_num_threads(original_num_threads);")
        lines.append("    #endif")
        lines.append("}")

        if config.include_vector_overload:
            lines.append("")
            lines.append("/**")
            lines.append(" * Batch prediction (vector overload).")
            lines.append(" */")

            if config.use_template:
                lines.append("template <typename T>")

            lines.append(f"{static}inline void {fn}(")
            if config.use_template:
                lines.append("    const std::vector<T>& features,")
            else:
                lines.append(f"    const std::vector<{t}>& features,")
            lines.append("    size_t n_samples,")
            if config.use_template:
                lines.append("    std::vector<T>& results,")
            else:
                lines.append(f"    std::vector<{t}>& results,")
            lines.append(f"    int n_threads{nthreads_default}")
            lines.append(") {")
            lines.append("    if (n_samples == 0) {")
            lines.append("        results.clear();")
            lines.append("        return;")
            lines.append("    }")
            lines.append("    results.resize(n_samples);")
            lines.append(
                f"    {fn}(features.data(), n_samples, features.size() / n_samples,"
            )
            lines.append("                  results.data(), n_threads);")
            lines.append("}")

        return "\n".join(lines)
