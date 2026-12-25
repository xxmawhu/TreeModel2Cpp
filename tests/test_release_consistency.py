"""Tests for programmatic docs/release consistency and CLI release controller.

DESIGN BACKGROUND: Release metadata and docs must stay synchronized via code.
DESIGN RATIONALE: Verify the live repository passes, injected drift is caught,
and release publish logic is idempotent and safe without credentials.
EVIDENCE: Unit tests exercise consistency violations and mocked PyPI/twine
paths; an integration test runs the real CLI build + twine check.
DEPENDENCIES: pytest, build, twine, stdlib.
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_TMP_DIR = Path(__file__).resolve().parent / ".tmp-pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

from treemodel2cpp import release_consistency  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_release_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "treemodel2cpp_release_cli", REPO_ROOT / "scripts" / "release.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_minimal_repo(dest: Path) -> None:
    files = [
        "pyproject.toml",
        "README.md",
        "model2so.py",
        ".pre-commit-config.yaml",
        "docs/rules.md",
        "docs/ADVANCED_METHODS.md",
        "docs/OPTIMIZATION_HISTORY_AND_LIMITS.md",
        "scripts/commit-hook.sh",
        "scripts/post-commit-hook.sh",
        "treemodel2cpp/__init__.py",
        "treemodel2cpp/types.py",
        "treemodel2cpp/core/auto_plan.py",
    ]
    for rel in files:
        src = REPO_ROOT / rel
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)


def _make_dummy_artifacts(
    dist: Path, version: str, package: str = "treemodel2cpp"
) -> None:
    dist.mkdir(parents=True, exist_ok=True)
    wheel = dist / f"{package}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("treemodel2cpp/__init__.py", "")
        zf.writestr("model2so.py", "")
    sdist = dist / f"{package}-{version}.tar.gz"
    root = f"{package}-{version}"
    with tarfile.open(sdist, "w:gz") as tf:
        for rel, content in (
            ("pyproject.toml", ""),
            ("README.md", ""),
            ("treemodel2cpp/__init__.py", ""),
        ):
            data = content.encode()
            info = tarfile.TarInfo(f"{root}/{rel}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_live_repository_is_consistent() -> None:
    assert release_consistency.check_consistency(REPO_ROOT) == []
    assert (
        release_consistency.check_consistency(
            REPO_ROOT,
            expected_version="v" + release_consistency.read_package_version(REPO_ROOT),
        )
        == []
    )
    assert "cross_sample_simd" in release_consistency.read_supported_methods(REPO_ROOT)
    assert release_consistency.read_supported_target_isas(REPO_ROOT) == (
        "auto",
        "avx2",
        "avx512",
        "scalar",
    )


def test_version_drift_detected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_minimal_repo(repo)
    pyproject = repo / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text().replace('version = "0.3.0"', 'version = "9.9.9"', 1)
    )
    errors = release_consistency.check_consistency(repo)
    assert any("version mismatch" in e for e in errors)
    assert any(
        "expected release version" in e
        for e in release_consistency.check_consistency(repo, expected_version="v0.0.1")
    )


@pytest.mark.parametrize(
    ("mutator", "needle"),
    [
        (
            lambda r: (r / "treemodel2cpp/types.py").write_text(
                (r / "treemodel2cpp/types.py")
                .read_text()
                .replace('    "if_else",\n', "")
            ),
            "method list mismatch",
        ),
        (
            lambda r: (r / "README.md").write_text(
                (r / "README.md")
                .read_text()
                .replace('| `method="cross_sample_simd"`', "| removed |")
            ),
            "README method table mismatch",
        ),
        (
            lambda r: (r / "docs/ADVANCED_METHODS.md").write_text(
                (r / "docs/ADVANCED_METHODS.md")
                .read_text()
                .replace("| `cross_sample_simd` |", "| removed |")
            ),
            "ADVANCED_METHODS.md method table mismatch",
        ),
        (
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text() + "\nbdt2cpp legacy\n"
            ),
            "removed legacy name",
        ),
        (
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text() + "\n77 项通过、11 项跳过\n"
            ),
            "hardcodes environment-dependent pytest counts",
        ),
        (
            lambda r: (r / "docs/rules.md").write_text(
                (r / "docs/rules.md").read_text().replace("/opt/lib/site-packages", "x")
            ),
            "docs/rules.md missing release target",
        ),
        (
            lambda r: (r / "README.md").write_text(
                (r / "README.md").read_text().replace("merge_identical", "merged")
            ),
            "README.md missing merge_identical documentation",
        ),
        (
            lambda r: (r / "docs/ADVANCED_METHODS.md").write_text(
                (r / "docs/ADVANCED_METHODS.md")
                .read_text()
                .replace("merge_identical", "merged")
            ),
            "docs/ADVANCED_METHODS.md missing merge_identical documentation",
        ),
        (
            lambda r: (r / "treemodel2cpp/__init__.py").write_text(
                (r / "treemodel2cpp/__init__.py")
                .read_text()
                .replace(
                    "merge_identical: bool = True", "merge_identical: bool = False", 1
                )
            ),
            "merge_identical default must be True",
        ),
        (
            lambda r: (r / "treemodel2cpp/__init__.py").write_text(
                (r / "treemodel2cpp/__init__.py")
                .read_text()
                .replace("    merge_identical: bool = True,\n", "", 1)
            ),
            "gen_header missing merge_identical option",
        ),
    ],
)
def test_injected_drift_detected(tmp_path: Path, mutator: Any, needle: str) -> None:
    repo = tmp_path / "repo"
    _make_minimal_repo(repo)
    mutator(repo)
    errors = release_consistency.check_consistency(repo)
    assert any(needle in e for e in errors), errors


def test_check_cli_success_and_failure(tmp_path: Path) -> None:
    ok = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/check_release_consistency.py")],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert ok.returncode == 0, ok.stderr
    bad = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/check_release_consistency.py"),
            "--expected-version",
            "v0.0.0",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert bad.returncode == 1
    assert "expected release version" in bad.stderr


def test_validate_artifacts_accepts_clean_and_rejects_forbidden(tmp_path: Path) -> None:
    release = _load_release_module()
    dist = tmp_path / "dist"
    _make_dummy_artifacts(dist, "0.3.0")
    assert release.validate_artifacts(dist, "0.3.0") == []

    wheel = dist / "treemodel2cpp-0.3.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "a") as zf:
        zf.writestr("treemodel2cpp/memory/root.md", "secret")
    errors = release.validate_artifacts(dist, "0.3.0")
    assert any("forbidden path" in e and "memory" in e for e in errors)


def test_publish_skips_existing_version_and_missing_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _load_release_module()
    dist = tmp_path / "dist"
    _make_dummy_artifacts(dist, "0.3.0")
    called: list[Any] = []

    monkeypatch.setattr(release, "pypi_has_version", lambda version: True)
    assert release.publish_action(tmp_path, dist, "0.3.0") == 0
    assert called == []

    monkeypatch.setattr(release, "pypi_has_version", lambda version: False)
    monkeypatch.setattr(release, "has_publish_credentials", lambda: False)
    assert release.publish_action(tmp_path, dist, "0.3.0") == 2
    assert (
        release.publish_action(tmp_path, dist, "0.3.0", allow_missing_credentials=True)
        == 0
    )

    monkeypatch.setattr(release, "has_publish_credentials", lambda: True)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        called.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(release.subprocess, "run", fake_run)
    assert release.publish_action(tmp_path, dist, "0.3.0") == 0
    assert called and "upload" in called[0][0]
    assert any(arg.endswith(".whl") for arg in called[0][0])
    assert any(arg.endswith(".tar.gz") for arg in called[0][0])


def test_pypi_has_version_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    release = _load_release_module()

    class FakeResponse:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.payload = payload

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(self.payload).encode()

    monkeypatch.setattr(
        release.urllib.request,
        "urlopen",
        lambda url, timeout=15: FakeResponse({"releases": {"0.2.0": []}}),
    )
    assert release.pypi_has_version("0.2.0") is True
    assert release.pypi_has_version("0.3.0") is False


def test_release_build_integration(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/release.py"),
            "build",
            "--dist-dir",
            str(dist),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=240,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list(dist.glob("treemodel2cpp-*.whl"))
    sdists = list(dist.glob("treemodel2cpp-*.tar.gz"))
    assert len(wheels) == 1 and len(sdists) == 1
