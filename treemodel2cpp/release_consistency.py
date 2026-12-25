"""Programmatic consistency checks between code metadata and release docs.

DESIGN BACKGROUND:
    The user requires documentation and release metadata to stay in sync
    without relying on manual review.  Version numbers, public method/ISA
    lists and release-path descriptions previously drifted between
    ``pyproject.toml``, ``treemodel2cpp/__init__.py``, ``types.py``, the CLI,
    README and project docs.

DESIGN RATIONALE:
    Keep this module dependency-free (standard library only) and parse source
    files with AST/regex instead of importing heavy optional model packages.
    The same checks are invoked by pre-commit, commit-hook, CI, release.py and
    tests so every release path runs the identical gate.

EVIDENCE:
    ``tests/test_release_consistency.py`` asserts the live repository passes
    and that injected violations are detected; ``scripts/release.py`` calls
    :func:`check_consistency` before building/uploading.

DEPENDENCIES:
    Standard library only.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

__all__ = [
    "check_consistency",
    "find_repo_root",
    "read_package_version",
    "read_supported_methods",
    "read_supported_target_isas",
]


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking up to ``pyproject.toml``."""
    current = (start or Path(__file__).resolve()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "treemodel2cpp" / "__init__.py"
        ).is_file():
            return candidate
    raise FileNotFoundError(f"Unable to locate repository root from {current}")


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _literal_assignment(tree: ast.Module, name: str) -> object:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id == name
                and node.value is not None
            ):
                return ast.literal_eval(node.value)
    raise KeyError(f"Assignment {name!r} not found")


def _read_pyproject_version(root: Path) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib

        data = tomllib.loads(text)
        return str(data["project"]["version"])
    except ModuleNotFoundError:
        match = re.search(
            r'(?ms)^\[project\]\s*.*?^version\s*=\s*"([^"]+)"',
            text,
        )
        if not match:
            raise ValueError("Unable to parse [project].version from pyproject.toml")
        return match.group(1)


def read_package_version(root: Path | None = None) -> str:
    """Return ``treemodel2cpp.__version__`` from the package source."""
    repo = find_repo_root(root)
    value = _literal_assignment(
        _parse(repo / "treemodel2cpp" / "__init__.py"), "__version__"
    )
    if not isinstance(value, str):
        raise ValueError("__version__ must be a string")
    return value


def read_supported_methods(root: Path | None = None) -> tuple[str, ...]:
    """Return ``SUPPORTED_METHODS`` from the package source."""
    repo = find_repo_root(root)
    value = _literal_assignment(
        _parse(repo / "treemodel2cpp" / "__init__.py"), "SUPPORTED_METHODS"
    )
    if not isinstance(value, tuple) or not all(isinstance(v, str) for v in value):
        raise ValueError("SUPPORTED_METHODS must be a tuple of strings")
    return value


def read_supported_target_isas(root: Path | None = None) -> tuple[str, ...]:
    """Return ``SUPPORTED_TARGET_ISAS`` from ``core/auto_plan.py``."""
    repo = find_repo_root(root)
    value = _literal_assignment(
        _parse(repo / "treemodel2cpp" / "core" / "auto_plan.py"),
        "SUPPORTED_TARGET_ISAS",
    )
    if not isinstance(value, tuple) or not all(isinstance(v, str) for v in value):
        raise ValueError("SUPPORTED_TARGET_ISAS must be a tuple of strings")
    return value


def _read_methodtype_literal(root: Path) -> tuple[str, ...]:
    tree = _parse(root / "treemodel2cpp" / "types.py")
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(t, ast.Name) and t.id == "MethodType" for t in node.targets
        ):
            continue
        value = node.value
        if (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and value.value.id == "Literal"
        ):
            elts = value.slice.elts if isinstance(value.slice, ast.Tuple) else []
            result = tuple(
                e.value
                for e in elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            )
            return result
    raise ValueError("MethodType Literal not found in types.py")


def _read_function_keyword_default(
    root: Path, func_name: str, keyword: str
) -> object | None:
    """Return the literal default of ``keyword`` in a public function."""
    tree = _parse(root / "treemodel2cpp" / "__init__.py")
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name != func_name:
            continue
        args = node.args
        pos_names = [a.arg for a in args.args]
        defaults = list(args.defaults)
        offset = len(pos_names) - len(defaults)
        for idx, name in enumerate(pos_names):
            if name == keyword and idx >= offset:
                return ast.literal_eval(defaults[idx - offset])
        for kwarg, default in zip(args.kwonlyargs, args.kw_defaults):
            if kwarg.arg == keyword and default is not None:
                return ast.literal_eval(default)
        return None
    return None


def _extract_markdown_method_table(text: str) -> set[str]:
    return set(re.findall(r'^\|\s*`method="([a-z0-9_]+)"`\s*\|', text, re.M))


def _extract_advanced_method_table(text: str) -> set[str]:
    start = text.find("### 1. `method`")
    end = text.find("### 2. `target_isa`")
    if start == -1 or end == -1 or end <= start:
        return set()
    section = text[start:end]
    found = set(re.findall(r"^\|\s*`([a-z0-9_]+)`(?:（默认）)?\s*\|", section, re.M))
    found.discard("method")
    return found


def check_consistency(
    root: Path | None = None, *, expected_version: str | None = None
) -> list[str]:
    """Return a list of consistency violations (empty means clean).

    Checks:
      1. ``pyproject.toml`` version == ``treemodel2cpp.__version__`` == optional
         ``expected_version`` (release tag).
      2. Public method list matches ``types.MethodType``, CLI parser choices,
         README method table and ``docs/ADVANCED_METHODS.md`` table.
      3. Public target ISA list matches CLI choices and both docs mention every
         ISA.
      4. Public docs contain no removed legacy package name.
      5. Main docs do not hardcode environment-dependent pytest pass/skip
         counts; they point at pytest/CI instead.
      6. Release mechanism wiring: pre-commit, commit hook and post-commit hook
         reference the consistency/release scripts (local only, no automatic
         PyPI upload) and ``docs/rules.md`` agrees with the release target paths.
      7. Public ``merge_identical`` option: ``gen_header`` and ``build_so``
         expose it with default ``True`` and both README and ADVANCED_METHODS
         document it, so the productized equivalence-class merge cannot drift
         out of the API or docs.
    """
    repo = find_repo_root(root)
    errors: list[str] = []

    try:
        pyproject_version = _read_pyproject_version(repo)
        package_version = read_package_version(repo)
        methods = read_supported_methods(repo)
        isas = read_supported_target_isas(repo)
    except Exception as exc:  # pragma: no cover - defensive parse failure
        return [f"metadata parse failed: {type(exc).__name__}: {exc}"]

    if pyproject_version != package_version:
        errors.append(
            "version mismatch: pyproject.toml="
            f"{pyproject_version!r} != __version__={package_version!r}"
        )
    if expected_version is not None:
        normalized = expected_version.removeprefix("v")
        if normalized != pyproject_version:
            errors.append(
                f"expected release version {expected_version!r} does not match "
                f"pyproject.toml version {pyproject_version!r}"
            )

    try:
        literal_methods = _read_methodtype_literal(repo)
    except Exception as exc:
        errors.append(f"MethodType parse failed: {exc}")
        literal_methods = ()
    if literal_methods and tuple(literal_methods) != tuple(methods):
        errors.append(
            "method list mismatch: types.MethodType="
            f"{literal_methods!r} != SUPPORTED_METHODS={methods!r}"
        )

    cli_text = (repo / "model2so.py").read_text(encoding="utf-8")
    if "choices=list(treemodel2cpp.SUPPORTED_METHODS)" not in cli_text:
        errors.append("model2so.py --method choices must use SUPPORTED_METHODS")
    if "choices=list(treemodel2cpp.SUPPORTED_TARGET_ISAS)" not in cli_text:
        errors.append("model2so.py --target_isa choices must use SUPPORTED_TARGET_ISAS")

    readme = (repo / "README.md").read_text(encoding="utf-8")
    readme_methods = _extract_markdown_method_table(readme)
    if readme_methods != set(methods):
        errors.append(
            "README method table mismatch: missing="
            f"{sorted(set(methods) - readme_methods)}, extra="
            f"{sorted(readme_methods - set(methods))}"
        )

    advanced_path = repo / "docs" / "ADVANCED_METHODS.md"
    advanced = advanced_path.read_text(encoding="utf-8")
    advanced_methods = _extract_advanced_method_table(advanced)
    if advanced_methods != set(methods):
        errors.append(
            "docs/ADVANCED_METHODS.md method table mismatch: missing="
            f"{sorted(set(methods) - advanced_methods)}, extra="
            f"{sorted(advanced_methods - set(methods))}"
        )

    for isa in isas:
        if f"`{isa}`" not in readme and f'`"{isa}"`' not in readme:
            errors.append(f"README missing target_isa `{isa}`")
        if f"`{isa}`" not in advanced and f'`"{isa}"`' not in advanced:
            errors.append(f"docs/ADVANCED_METHODS.md missing target_isa `{isa}`")

    public_docs = [repo / "README.md", *sorted((repo / "docs").glob("*.md"))]
    for path in public_docs:
        text = path.read_text(encoding="utf-8")
        if "bdt2cpp" in text:
            errors.append(
                f"{path.relative_to(repo)} contains removed legacy name bdt2cpp"
            )

    count_pattern = re.compile(
        r"\d+\s*项通过|\d+\s*项跳过|\b\d+\s+passed\b", re.IGNORECASE
    )
    for rel in ("README.md", "docs/OPTIMIZATION_HISTORY_AND_LIMITS.md"):
        text = (repo / rel).read_text(encoding="utf-8")
        if count_pattern.search(text):
            errors.append(
                f"{rel} hardcodes environment-dependent pytest counts; "
                "point to pytest/CI instead"
            )

    rules = (repo / "docs" / "rules.md").read_text(encoding="utf-8")
    for required in ("PyPI", "/opt/lib/site-packages"):
        if required not in rules:
            errors.append(f"docs/rules.md missing release target {required!r}")

    for func_name in ("gen_header", "build_so"):
        default = _read_function_keyword_default(repo, func_name, "merge_identical")
        if default is None:
            errors.append(
                f"treemodel2cpp/__init__.py {func_name} missing merge_identical option"
            )
        elif default is not True:
            errors.append(
                f"treemodel2cpp/__init__.py {func_name} merge_identical default "
                f"must be True, got {default!r}"
            )
    for rel, text in (("README.md", readme), ("docs/ADVANCED_METHODS.md", advanced)):
        if "merge_identical" not in text:
            errors.append(f"{rel} missing merge_identical documentation")

    required_markers: dict[str, tuple[tuple[str, ...], ...]] = {
        ".pre-commit-config.yaml": (("check_release_consistency.py",),),
        "scripts/commit-hook.sh": (("check_release_consistency.py",),),
        "scripts/post-commit-hook.sh": (("treemodel2cpp-", "build --wheel"),),
        "scripts/release.py": (("check", "build", "publish"),),
    }
    for rel, marker_groups in required_markers.items():
        path = repo / rel
        if not path.is_file():
            errors.append(f"missing release wiring file: {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        for group in marker_groups:
            for marker in group:
                if marker not in text:
                    errors.append(
                        f"{rel} missing release/consistency marker {marker!r}"
                    )

    return errors
