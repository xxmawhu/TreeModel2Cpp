#!/usr/bin/env python3
"""测试全路径填充算法的正确性."""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from scipy.stats import pearsonr
import lightgbm as lgb
from treemodel2cpp.core.parser import ModelParser


def test_full_path_precision():
    """验证全路径填充算法的精确性."""
    print("=" * 60)
    print("测试全路径填充算法")
    print("=" * 60)

    # 创建非对称树模型
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    X = np.random.randn(n_samples, n_features)
    y = np.random.randn(n_samples)

    model = lgb.LGBMRegressor(
        n_estimators=5,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.1,
        random_state=42,
        verbose=-1,
    )
    model.fit(X, y)

    # 解析模型（需要获取 booster 对象）
    parser = ModelParser()
    booster = model.booster_
    trees = parser.parse(booster)

    print("\n模型信息:")
    print(f"  树数量: {len(trees)}")
    print(f"  特征数: {n_features}")

    # 对每棵树测试
    test_samples = np.random.randn(1000, n_features)

    for i, tree in enumerate(trees):
        print(f"\n树 {i}:")
        print(f"  原始叶子数: {tree.num_leaves}")

        # 转换为对称树
        oblivious = tree.to_oblivious_full_path()

        print(f"  对称树深度: {oblivious.depth}")
        print(f"  对称树LUT大小: {len(oblivious.leaf_values)} = 2^{oblivious.depth}")
        print(f"  分裂条件数量: {oblivious.depth}")

        # 测试精度
        orig_preds = []
        ob_preds = []

        for sample in test_samples:
            # 原始树预测
            node_id = 0
            while node_id >= 0:
                feat = tree.split_feature[node_id]
                th = tree.threshold[node_id]
                if sample[feat] <= th:
                    node_id = tree.left_child[node_id]
                else:
                    node_id = tree.right_child[node_id]

            leaf_idx = -node_id - 1
            orig_pred = tree.leaf_value[leaf_idx]
            orig_preds.append(orig_pred)

            # 对称树预测
            idx = 0
            for d in range(oblivious.depth):
                feat = oblivious.feature_ids[d]
                th = oblivious.thresholds[d]
                if sample[feat] > th:
                    idx |= 1 << d

            ob_pred = oblivious.leaf_values[idx]
            ob_preds.append(ob_pred)

        # 计算相关性
        orig_arr = np.array(orig_preds)
        ob_arr = np.array(ob_preds)

        correlation = pearsonr(orig_arr, ob_arr)[0]
        max_diff = np.max(np.abs(orig_arr - ob_arr))
        mean_diff = np.mean(np.abs(orig_arr - ob_arr))

        print("  精度测试:")
        print(f"    Correlation: {correlation:.6f}")
        print(f"    Max Diff: {max_diff:.6e}")
        print(f"    Mean Diff: {mean_diff:.6e}")

        assert correlation > 0.9999, f"tree {i}: correlation={correlation}"
        assert max_diff < 1e-10, f"tree {i}: max_diff={max_diff}"
        if correlation > 0.9999 and max_diff < 1e-10:
            print("    ✓ 精确转换!")
        else:
            print("    ✗ 有精度损失!")

            # 检查哪些叶子有问题
            unique_orig = np.unique(orig_arr)
            unique_ob = np.unique(ob_arr)
            print(f"    原始树叶子数: {len(unique_orig)}")
            print(f"    对称树叶子数: {len(unique_ob)}")

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_full_path_precision()
