#!/usr/bin/env python3
"""Evaluate feature-affinity regrouping benefit across model families.

DESIGN BACKGROUND:
    ``blend_regroup`` (pre-broadcast blend + affinity regrouping) was
    discovered on CatBoost 500 trees depth=6.  Production adoption requires
    evidence about symmetric vs asymmetric trees, depths, tree counts and
    feature-repetition levels.

DESIGN RATIONALE:
    The number of blend instructions per 8-tree group depends only on the
    number of distinct features at each depth, so this script measures:
    - d histograms and expected blend ops before/after affinity regrouping
    - effective feature pool size per depth (distinct features among LUT
      trees at that depth), to explain when regrouping can reduce blends
    Configurations cover CatBoost depths 4/6/8/10, XGBoost max_depth 4/6/8
    with min_child_weight=0/lambda=0 so all 500 trees keep the requested depth,
    LightGBM max_depth=6 num_leaves 15/31/63, and synthetic symmetric forests with
    feature pool sizes 2..32.  LUT cutoff follows production hybrid k_cap=12.

EVIDENCE:
    Output JSON is written under ``.var/regroup/``; logs under ``log/``.
    Latency is measured separately by ``tools/benchmark_variants.py`` with
    the production methods.

DEPENDENCIES:
    numpy, loguru, scikit-learn, catboost, xgboost, lightgbm.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from treemodel2cpp.core.parser import ModelParser  # noqa: E402
from treemodel2cpp.core.regroup import (  # noqa: E402
    affinity_regroup,
    blend_operations,
)
from treemodel2cpp.core.tree import ObliviousTreeData, TreeData  # noqa: E402

OUT = ROOT / ".var" / "regroup"
LOG_DIR = ROOT / "log"
K_CAP = 12


def _setup_logger() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    logger.remove()
    logger.add(
        str(LOG_DIR / "evaluate_regroup.{time:YYYYMMDDTHH}.log"),
        rotation="1 hour",
    )


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` atomically via a sibling temporary file and os.replace."""
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(text)
    os.replace(tmp_path, path)


def _d_hist_and_ops(
    trees: list[ObliviousTreeData],
) -> tuple[dict[int, int], int, float]:
    """Return distinct-feature histogram, blend ops and mean d for tree order.

    Trees are bucketed by oblivious depth (which equals production per-k groups).
    """
    groups: dict[int, list[ObliviousTreeData]] = {}
    for tree in trees:
        groups.setdefault(tree.depth, []).append(tree)
    hist: collections.Counter[int] = collections.Counter()
    ops = 0
    for depth in sorted(groups):
        ts = groups[depth]
        for g in range(len(ts) // 8):
            block = ts[g * 8 : (g + 1) * 8]
            for d in range(depth):
                distinct = len({t.feature_ids[d] for t in block})
                hist[distinct] += 1
        ops += blend_operations([t.feature_ids for t in ts])
    mean_d = sum(k * v for k, v in hist.items()) / sum(hist.values()) if hist else 0.0
    return dict(sorted(hist.items())), ops, mean_d


def _regroup_by_depth(
    trees: list[ObliviousTreeData],
) -> list[ObliviousTreeData]:
    """Apply production affinity regrouping within each oblivious depth group."""
    groups: dict[int, list[ObliviousTreeData]] = {}
    for tree in trees:
        groups.setdefault(tree.depth, []).append(tree)
    ordered: list[ObliviousTreeData] = []
    for depth in sorted(groups):
        ordered.extend(affinity_regroup(groups[depth], lambda t: t.feature_ids))
    return ordered


def _stats_from_trees(trees: list[TreeData], *, k_cap: int = K_CAP) -> dict[str, Any]:
    """Collect LUT coverage, effective feature pools and blend-op reduction."""
    ks = [tree.get_oblivious_k() for tree in trees]
    selected = [tree for tree, k in zip(trees, ks) if 1 <= k <= k_cap]
    obl = [tree.to_oblivious(max_k=k_cap) for tree in selected]
    regrouped = _regroup_by_depth(obl)
    hist, ops, mean_d = _d_hist_and_ops(obl)
    hist_r, ops_r, mean_d_r = _d_hist_and_ops(regrouped)
    groups: dict[int, list[ObliviousTreeData]] = {}
    for tree in obl:
        groups.setdefault(tree.depth, []).append(tree)
    pool_sizes = {}
    for depth, ts in sorted(groups.items()):
        ds = [len({t.feature_ids[d] for t in ts}) for d in range(depth)]
        pool_sizes[str(depth)] = {
            "min": min(ds) if ds else 0,
            "max": max(ds) if ds else 0,
            "mean": float(np.mean(ds)) if ds else 0.0,
        }
    return {
        "n_trees": len(trees),
        "n_lut_trees": len(obl),
        "k_histogram": {str(k): v for k, v in sorted(collections.Counter(ks).items())},
        "effective_feature_pool_by_depth": pool_sizes,
        "d_hist": {str(k): v for k, v in hist.items()},
        "d_hist_regroup": {str(k): v for k, v in hist_r.items()},
        "mean_distinct_features": mean_d,
        "mean_distinct_features_regroup": mean_d_r,
        "blend_ops": ops,
        "blend_ops_regroup": ops_r,
        "blend_ops_reduction": (1.0 - ops_r / ops) if ops else 0.0,
        "ok": ops_r <= ops,
    }


def _synthetic_trees(
    n_trees: int, depth: int, pool_size: int, seed: int = 20261224
) -> list[TreeData]:
    """Build symmetric trees sampling each layer feature from ``pool_size``."""
    rng = np.random.default_rng(seed)
    trees: list[TreeData] = []
    n_nodes = (1 << depth) - 1
    n_leaves = 1 << depth
    for tid in range(n_trees):
        feats = rng.integers(0, pool_size, size=depth)
        left: list[int] = []
        right: list[int] = []
        splits: list[int] = []
        thresholds: list[float] = []
        for node in range(n_nodes):
            lc = 2 * node + 1
            rc = 2 * node + 2
            left.append(lc if lc < n_nodes else -(lc - n_nodes + 1))
            right.append(rc if rc < n_nodes else -(rc - n_nodes + 1))
            layer = (node + 1).bit_length() - 1
            splits.append(int(feats[layer]))
            thresholds.append(0.25 + layer * 0.5)
        trees.append(
            TreeData(
                tree_id=tid,
                num_leaves=n_leaves,
                split_feature=splits,
                threshold=thresholds,
                left_child=left,
                right_child=right,
                leaf_value=[float(tid + i) for i in range(n_leaves)],
                use_strict_lt=False,
            )
        )
    return trees


def _build_real_trees(namespace: str) -> dict[str, list[TreeData]]:
    """Train real CatBoost/XGBoost/LightGBM models on the same data split."""
    from catboost import CatBoostClassifier
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    x_train, _, y_train, _ = train_test_split(
        X, y, test_size=100, random_state=42, stratify=y
    )
    parser = ModelParser()
    out: dict[str, list[TreeData]] = {}
    if "catboost" in namespace:
        for depth in (4, 6, 8, 10):
            model = CatBoostClassifier(
                iterations=500,
                depth=depth,
                learning_rate=0.1,
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
            ).fit(x_train, y_train)
            out[f"catboost_d{depth}"] = parser.parse(model)
    if "xgboost" in namespace:
        import xgboost as xgb

        dtr = xgb.DMatrix(x_train, label=y_train)
        for depth in (4, 6, 8):
            model = xgb.train(
                {
                    "max_depth": depth,
                    "eta": 0.1,
                    "objective": "binary:logistic",
                    "seed": 42,
                    # Keep all 500 trees at the requested depth; default
                    # min_child_weight=1 collapses later trees to stumps.
                    "min_child_weight": 0.0,
                    "lambda": 0.0,
                    "nthread": 1,
                },
                dtr,
                num_boost_round=500,
            )
            out[f"xgboost_d{depth}"] = parser.parse(model)
    if "lightgbm" in namespace:
        import lightgbm as lgb

        for leaves in (15, 31, 63):
            model = lgb.train(
                {
                    "objective": "binary",
                    "max_depth": 6,
                    "num_leaves": leaves,
                    "learning_rate": 0.1,
                    "seed": 42,
                    "verbose": -1,
                    "num_threads": 1,
                    # Same depth-6 stable setting as benchmark_variants.py.
                    "min_child_samples": 20,
                    "min_sum_hessian_in_leaf": 0.0,
                    "min_split_gain": 0.0,
                },
                lgb.Dataset(x_train, label=y_train),
                num_boost_round=500,
            )
            out[f"lightgbm_nl{leaves}"] = parser.parse(model)
    return out


@logger.catch(reraise=True)
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--models",
        default="catboost,xgboost,lightgbm",
        help="comma-separated real model families",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=OUT / "universality-results.json",
    )
    args = ap.parse_args()
    _setup_logger()
    families = [n.strip() for n in args.models.split(",") if n.strip()]
    results: dict[str, Any] = {"real": {}, "synthetic": {}}
    real_trees = _build_real_trees(",".join(families))
    for name, trees in real_trees.items():
        rec = _stats_from_trees(trees)
        results["real"][name] = rec
        logger.info(
            "{} lut={}/{} d={:.2f}->{:.2f} blend_ops {}->{} (-{:.1%})",
            name,
            rec["n_lut_trees"],
            rec["n_trees"],
            rec["mean_distinct_features"],
            rec["mean_distinct_features_regroup"],
            rec["blend_ops"],
            rec["blend_ops_regroup"],
            rec["blend_ops_reduction"],
        )
    for pool in (2, 4, 8, 16, 32):
        name = f"synthetic_catboost_d6_pool{pool}"
        trees = _synthetic_trees(500, 6, pool)
        rec = _stats_from_trees(trees)
        results["synthetic"][name] = rec
        logger.info(
            "{} d={:.2f}->{:.2f} blend_ops {}->{} (-{:.1%})",
            name,
            rec["mean_distinct_features"],
            rec["mean_distinct_features_regroup"],
            rec["blend_ops"],
            rec["blend_ops_regroup"],
            rec["blend_ops_reduction"],
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(args.output, json.dumps(results, indent=2) + "\n")
    logger.info("wrote {}", args.output)
    table = [
        "| 配置 | LUT 树 | k 分布 | d 均值(原→重分组) | blend 操作(原→重分组) | 降幅 |",
        "|------|--------|--------|-------------------|-----------------------|------|",
    ]
    for section in ("real", "synthetic"):
        for name, rec in results[section].items():
            kh = rec["k_histogram"]
            k_text = f"{len(kh)} 档 ({min(map(int, kh))}..{max(map(int, kh))})"
            table.append(
                f"| {name} | {rec['n_lut_trees']}/{rec['n_trees']} | {k_text} | "
                f"{rec['mean_distinct_features']:.2f}→"
                f"{rec['mean_distinct_features_regroup']:.2f} | "
                f"{rec['blend_ops']}→{rec['blend_ops_regroup']} | "
                f"{rec['blend_ops_reduction']:.1%} |"
            )
    table_path = args.output.with_suffix(".md")
    _atomic_write_text(table_path, "\n".join(table) + "\n")
    logger.info("wrote {}", table_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
