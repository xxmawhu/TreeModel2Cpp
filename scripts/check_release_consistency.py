#!/usr/bin/env python3
"""CLI wrapper for treemodel2cpp.release_consistency.

Zero-argument default checks the current repository.  ``--expected-version``
can be supplied by a release workflow/tag check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from treemodel2cpp.release_consistency import check_consistency  # noqa: E402


@logger.catch(reraise=True)
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-version", default=None)
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, format="{message}")
    errors = check_consistency(REPO_ROOT, expected_version=args.expected_version)
    if errors:
        for error in errors:
            logger.error(f"consistency violation: {error}")
        logger.error(f"release consistency failed: {len(errors)} violation(s)")
        return 1
    logger.info("release consistency: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
