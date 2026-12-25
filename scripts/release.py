#!/usr/bin/env python3
"""Command-line release controller for treemodel2cpp.

Provides deterministic CLI-only release steps:
  check   - run programmatic docs/metadata consistency checks
  build   - clean dist, build sdist + wheel, verify archives, twine check
  publish - upload to PyPI via twine if version is not already published
  release - check + build + publish

No web UI action is required.  Authentication uses standard twine sources:
``TWINE_USERNAME``/``TWINE_PASSWORD`` (e.g. username ``__token__`` and a PyPI
API token) or ``~/.pypirc``.  In CI, tag-triggered workflow can use PyPI
Trusted Publishing.  When credentials are absent, ``--allow-missing-credentials``
makes publish a logged BLOCKED skip (exit 0); without the flag it exits 2.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from loguru import logger

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from treemodel2cpp.release_consistency import (  # noqa: E402
    check_consistency,
    read_package_version,
)

PACKAGE_NAME = "treemodel2cpp"
PYPI_JSON_URL = "https://pypi.org/pypi/treemodel2cpp/json"
FORBIDDEN_ARCHIVE_PARTS = {
    "memory",
    "issues",
    "plan",
    "log",
    "end_task",
    "tmp-issues",
    "notion-docs",
    ".var",
    "AGENTS.md",
}


def _argparse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("check", "build", "publish", "release"),
        nargs="?",
        default="release",
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dist-dir", type=Path, default=None)
    parser.add_argument("--expected-version", default=None)
    parser.add_argument(
        "--allow-missing-credentials",
        action="store_true",
        help="publish: log BLOCKED and exit 0 when twine credentials are absent",
    )
    return parser


def _setup_logging() -> None:
    logger.remove()
    logger.add(sys.stderr, format="{message}")


def _run(cmd: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    logger.info("$ {}", " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd, text=True, check=False)


def check_action(root: Path, expected_version: str | None = None) -> int:
    errors = check_consistency(root, expected_version=expected_version)
    if errors:
        for error in errors:
            logger.error(f"consistency violation: {error}")
        logger.error(f"release consistency failed: {len(errors)} violation(s)")
        return 1
    logger.info("release consistency: OK")
    return 0


def _artifact_paths(dist_dir: Path, version: str) -> tuple[list[Path], list[Path]]:
    wheels = sorted(dist_dir.glob(f"{PACKAGE_NAME}-{version}-*.whl"))
    sdists = sorted(dist_dir.glob(f"{PACKAGE_NAME}-{version}.tar.gz"))
    return wheels, sdists


def validate_artifacts(dist_dir: Path, version: str) -> list[str]:
    """Return validation errors for built sdist/wheel artifacts."""
    errors: list[str] = []
    wheels, sdists = _artifact_paths(dist_dir, version)
    if len(wheels) != 1:
        errors.append(f"expected exactly 1 wheel for {version}, found {len(wheels)}")
    if len(sdists) != 1:
        errors.append(f"expected exactly 1 sdist for {version}, found {len(sdists)}")
    if errors:
        return errors

    wheel = wheels[0]
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
    if not any(name.startswith("treemodel2cpp/") for name in names):
        errors.append("wheel missing treemodel2cpp package")
    if not any(
        name.endswith("/model2so.py") or name == "model2so.py" for name in names
    ):
        errors.append("wheel missing model2so.py CLI module")
    for name in names:
        parts = set(Path(name).parts)
        bad = parts & FORBIDDEN_ARCHIVE_PARTS
        if bad:
            errors.append(f"wheel contains forbidden path {name} ({sorted(bad)})")

    sdist = sdists[0]
    with tarfile.open(sdist, mode="r:gz") as tf:
        names = tf.getnames()
    for required in ("pyproject.toml", "README.md", "treemodel2cpp/__init__.py"):
        if not any(name.endswith("/" + required) or name == required for name in names):
            errors.append(f"sdist missing required file {required}")
    for name in names:
        parts = set(Path(name).parts)
        bad = parts & FORBIDDEN_ARCHIVE_PARTS
        if bad:
            errors.append(f"sdist contains forbidden path {name} ({sorted(bad)})")

    return errors


def build_action(root: Path, dist_dir: Path, version: str) -> int:
    dist_dir.mkdir(parents=True, exist_ok=True)
    for pattern in (f"{PACKAGE_NAME}-*.whl", f"{PACKAGE_NAME}-*.tar.gz"):
        for old in dist_dir.glob(pattern):
            old.unlink()
    shutil.rmtree(root / "build", ignore_errors=True)

    build = _run(
        [
            sys.executable,
            "-m",
            "build",
            "--sdist",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(dist_dir),
            str(root),
        ],
        cwd=root,
    )
    if build.returncode != 0:
        logger.error("build failed with exit code {}", build.returncode)
        return 1

    errors = validate_artifacts(dist_dir, version)
    if errors:
        for error in errors:
            logger.error(f"artifact validation: {error}")
        return 1

    wheels, sdists = _artifact_paths(dist_dir, version)
    check = _run(
        [sys.executable, "-m", "twine", "check", str(wheels[0]), str(sdists[0])],
        cwd=root,
    )
    if check.returncode != 0:
        logger.error("twine check failed with exit code {}", check.returncode)
        return 1
    logger.info("built sdist+wheel and twine check: OK")
    return 0


def pypi_has_version(
    version: str, *, package: str = PACKAGE_NAME, timeout: float = 15.0
) -> bool:
    """Return True if ``version`` already exists on PyPI."""
    try:
        with urllib.request.urlopen(
            f"https://pypi.org/pypi/{package}/json", timeout=timeout
        ) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise RuntimeError(f"PyPI query failed: HTTP {exc.code}") from exc
    except Exception as exc:
        raise RuntimeError(f"PyPI query failed: {type(exc).__name__}: {exc}") from exc
    return version in data.get("releases", {})


def has_publish_credentials() -> bool:
    """Return whether twine credentials are available locally."""
    if os.environ.get("TWINE_PASSWORD"):
        return True
    pypirc = Path.home() / ".pypirc"
    return pypirc.is_file() and pypirc.stat().st_size > 0


def publish_action(
    root: Path,
    dist_dir: Path,
    version: str,
    *,
    allow_missing_credentials: bool = False,
) -> int:
    errors = validate_artifacts(dist_dir, version)
    if errors:
        for error in errors:
            logger.error(f"artifact validation: {error}")
        return 1

    try:
        exists = pypi_has_version(version)
    except RuntimeError as exc:
        logger.error(str(exc))
        return 1
    if exists:
        logger.info("PyPI already has {} {}; upload skipped", PACKAGE_NAME, version)
        return 0

    if not has_publish_credentials():
        message = (
            "PyPI upload blocked: credentials missing "
            "(set TWINE_USERNAME/TWINE_PASSWORD or ~/.pypirc)"
        )
        if allow_missing_credentials:
            # [log-review] 预期内场景：本地/CI 未配置 PyPI 凭据时按设计跳过上传，
            # 降级为 warning 而非 error，触发条件为凭据缺失，影响范围仅本次 PyPI 上传。
            logger.warning("BLOCKED: {}; continuing without PyPI upload", message)
            return 0
        logger.error("BLOCKED: {}", message)
        return 2

    wheels, sdists = _artifact_paths(dist_dir, version)
    env = os.environ.copy()
    if env.get("TWINE_PASSWORD") and not env.get("TWINE_USERNAME"):
        env["TWINE_USERNAME"] = "__token__"
    cmd = [
        sys.executable,
        "-m",
        "twine",
        "upload",
        "--non-interactive",
        str(wheels[0]),
        str(sdists[0]),
    ]
    logger.info("$ {}", " ".join(cmd))
    result = subprocess.run(cmd, cwd=root, text=True, check=False, env=env)
    if result.returncode != 0:
        logger.error("twine upload failed with exit code {}", result.returncode)
        return 1
    logger.info("published {} {} to PyPI: OK", PACKAGE_NAME, version)
    return 0


@logger.catch(reraise=True)
def main(argv: list[str] | None = None) -> int:
    args = _argparse().parse_args(argv)
    _setup_logging()
    root = args.root.resolve()
    dist_dir = (args.dist_dir or (root / ".var" / "dist")).resolve()
    version = read_package_version(root)

    if args.action == "check":
        return check_action(root, args.expected_version)

    if check_action(root, args.expected_version) != 0:
        return 1

    if args.action == "build":
        return build_action(root, dist_dir, version)

    if args.action == "publish":
        return publish_action(
            root,
            dist_dir,
            version,
            allow_missing_credentials=args.allow_missing_credentials,
        )

    build_rc = build_action(root, dist_dir, version)
    if build_rc != 0:
        return build_rc
    return publish_action(
        root,
        dist_dir,
        version,
        allow_missing_credentials=args.allow_missing_credentials,
    )


if __name__ == "__main__":
    raise SystemExit(main())
