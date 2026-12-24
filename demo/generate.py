"""Regenerate demo header files from a trained LightGBM model."""

from __future__ import annotations

import numpy as np
from loguru import logger

logger.info("Generating demo model...")

np.random.seed(42)
n_samples = 5000
n_features = 50
X = np.random.rand(n_samples, n_features)
y = (X[:, 0] * 0.5 + X[:, 1] * 0.3 + np.random.randn(n_samples) * 0.1 > 0.5).astype(
    float
)

import lightgbm as lgb

train_data = lgb.Dataset(X, label=y)
params = {
    "objective": "binary",
    "num_leaves": 40,
    "max_depth": 5,
    "verbose": -1,
}
model = lgb.train(params, train_data, num_boost_round=100)

import treemodel2cpp

for method in ["if_else", "branch_free", "bool_opr", "simd", "soa"]:
    save_path = f"demo/model_{method}.hpp"
    namespace = f"ml_{method}"
    treemodel2cpp.gen_header(
        model, save_path=save_path, namespace=namespace, method=method
    )
    logger.info(f"Generated {save_path} (method={method})")

logger.info("All demo files regenerated!")
