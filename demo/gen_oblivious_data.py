"""
用真实 LightGBM 模型测试 oblivious 路径索引 SIMD 方案。
分析 feature 重叠度，生成 C++ demo 数据。
"""

import lightgbm as lgb


def _ff(v: float) -> str:
    if v == 0.0:
        return "0.0f"
    return f"{v:.8g}f"


import numpy as np
from pathlib import Path

np.random.seed(42)
n_samples = 1000
n_features = 50
X = np.random.randn(n_samples, n_features)
y = (X[:, 0] * 2 + X[:, 1] * 3 + np.random.randn(n_samples) * 0.1).astype(np.float32)

params = {
    "objective": "regression",
    "learning_rate": 0.1,
    "num_leaves": 31,
    "max_depth": 5,
    "verbose": -1,
}
model = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=100)

import sys

sys.path.insert(0, "/opt/lib/site-packages")
import treemodel2cpp

trees = treemodel2cpp.ModelParser().parse(model)
print(f"Parsed {len(trees)} trees, max_depth=5, num_leaves=31")

# 转换为 oblivious 树（by_level 方法）
obl_trees = [t.to_oblivious() for t in trees]
print(f"Oblivious depth: {obl_trees[0].depth}")

# 分析 feature 重叠度
from collections import Counter

n_groups = len(obl_trees) // 8
total_layers = 0
shared_layers = 0
overlap_counts = Counter()

for g in range(n_groups):
    for d in range(obl_trees[0].depth):
        feats = []
        for lane in range(8):
            t = g * 8 + lane
            feats.append(obl_trees[t].feature_ids[d])
        cnt = Counter(feats)
        max_cnt = cnt.most_common(1)[0][1]
        overlap_counts[max_cnt] += 1
        total_layers += 1
        if max_cnt == 8:
            shared_layers += 1

print(f"\nFeature overlap analysis ({total_layers} group-layers):")
for k in sorted(overlap_counts.keys(), reverse=True):
    print(
        f"  {k}/8 trees share: {overlap_counts[k]} layers ({100 * overlap_counts[k] / total_layers:.1f}%)"
    )
print(
    f"\nFull overlap (8/8): {shared_layers}/{total_layers} ({100 * shared_layers / total_layers:.1f}%)"
)

# 生成 C++ 数据文件
depth = obl_trees[0].depth
n_leaves = 2**depth

# 标量版数据
fi_data = []
th_data = []
lv_data = []
for t in obl_trees:
    fi_data.extend(t.feature_ids)
    th_data.extend(t.thresholds)
    lv_data.extend(t.leaf_values)

# SIMD gather 版数据
gfi_data = []
gth_data = []
glv_data = []
for g in range(n_groups):
    for d in range(depth):
        for lane in range(8):
            t = g * 8 + lane
            gfi_data.append(obl_trees[t].feature_ids[d])
            gth_data.append(obl_trees[t].thresholds[d])
    for lane in range(8):
        t = g * 8 + lane
        glv_data.extend(obl_trees[t].leaf_values)

# 无 gather 版：众数 feature + 重新计算 LUT
shared_fi_data = []
nth_data = []
nlv_data = []

for g in range(n_groups):
    for d in range(depth):
        feats = [obl_trees[g * 8 + lane].feature_ids[d] for lane in range(8)]
        mode_feat = Counter(feats).most_common(1)[0][0]
        shared_fi_data.append(mode_feat)
        for lane in range(8):
            t = g * 8 + lane
            nth_data.append(obl_trees[t].thresholds[d])

    for lane in range(8):
        t_idx = g * 8 + lane
        tree = trees[t_idx]
        for idx in range(n_leaves):
            virt = {}
            for d in range(depth):
                feat = shared_fi_data[g * depth + d]
                thr = obl_trees[t_idx].thresholds[d]
                go_right = (idx & (1 << d)) != 0
                virt[feat] = thr + 0.001 if go_right else thr - 0.001

            current_node = 0
            while current_node >= 0:
                feat = int(tree.split_feature[current_node])
                thr = float(tree.threshold[current_node])
                val = virt.get(feat, thr - 0.001)
                if val <= thr:
                    current_node = tree.left_child[current_node]
                else:
                    current_node = tree.right_child[current_node]

            leaf_idx = -current_node - 1
            nlv_data.append(tree.leaf_value[leaf_idx])

# 生成测试样本
test_X = X[0]

# 写 C++ 数据头文件
hpp = f"""// Auto-generated oblivious tree data (LightGBM, 100 trees, depth={depth})
#pragma once
#include <cstddef>
#include <cstdint>

static constexpr int N_TREES = {len(obl_trees)};
static constexpr int DEPTH = {depth};
static constexpr int N_LEAVES = {n_leaves};
static constexpr int N_FEATURES = {n_features};
static constexpr int SIMD_W = 8;
static constexpr int N_GROUPS = {n_groups};

// Scalar data
static const int32_t fi[N_TREES * DEPTH] = {{{", ".join(str(v) for v in fi_data)}}};
static const float th[N_TREES * DEPTH] = {{{", ".join(f"{v:.8g}f" for v in th_data)}}};
static const float lv[N_TREES * N_LEAVES] = {{{", ".join(f"{v:.8g}f" for v in lv_data)}}};

// SIMD gather data
static const int32_t gfi[N_GROUPS * SIMD_W * DEPTH] = {{{", ".join(str(v) for v in gfi_data)}}};
static const float gth[N_GROUPS * SIMD_W * DEPTH] = {{{", ".join(f"{v:.8g}f" for v in gth_data)}}};
static const float glv[N_GROUPS * SIMD_W * N_LEAVES] = {{{", ".join(f"{v:.8g}f" for v in glv_data)}}};

// SIMD no-gather data (mode feature + recomputed LUT)
static const int32_t shared_fi[N_GROUPS * DEPTH] = {{{", ".join(str(v) for v in shared_fi_data)}}};
static const float nth[N_GROUPS * SIMD_W * DEPTH] = {{{", ".join(f"{v:.8g}f" for v in nth_data)}}};
static const float nlv_arr[N_GROUPS * SIMD_W * N_LEAVES] = {{{", ".join(f"{v:.8g}f" for v in nlv_data)}}};

// Test sample
static const float test_features[N_FEATURES] = {{{", ".join(f"{v:.8g}f" for v in test_X)}}};
"""

data_path = Path("demo/oblivious_model_data.hpp")
hpp_fixed = (
    hpp.replace(", 0f,", ", 0.0f,")
    .replace("{0f,", "{0.0f,")
    .replace(", 0f}", ", 0.0f}")
)
data_path.write_text(hpp_fixed)
print(f"\nGenerated {data_path} ({len(hpp_fixed)} bytes)")

# 计算参考结果
scalar_result = 0.0
for t in obl_trees:
    idx = 0
    for d in range(depth):
        if test_X[t.feature_ids[d]] > t.thresholds[d]:
            idx |= 1 << d
    scalar_result += t.leaf_values[idx]

# gather SIMD 结果（与标量完全相同）
gather_result = 0.0
for g in range(n_groups):
    paths = [0] * 8
    for d in range(depth):
        for lane in range(8):
            t = g * 8 + lane
            if test_X[obl_trees[t].feature_ids[d]] > obl_trees[t].thresholds[d]:
                paths[lane] |= 1 << d
    for lane in range(8):
        t = g * 8 + lane
        gather_result += obl_trees[t].leaf_values[paths[lane]]

# 无 gather 结果
no_gather_result = 0.0
for g in range(n_groups):
    paths = [0] * 8
    for d in range(depth):
        feat = shared_fi_data[g * depth + d]
        fval = test_X[feat]
        for lane in range(8):
            if fval > nth_data[g * 8 * depth + d * 8 + lane]:
                paths[lane] |= 1 << d
    for lane in range(8):
        no_gather_result += nlv_data[g * 8 * n_leaves + lane * n_leaves + paths[lane]]

print("\nReference results:")
print(f"  Scalar:       {scalar_result:.8f}")
print(
    f"  SIMD gather:  {gather_result:.8f} (diff: {abs(gather_result - scalar_result):.2e})"
)
print(
    f"  SIMD no-gath: {no_gather_result:.8f} (diff: {abs(no_gather_result - scalar_result):.2e})"
)

# LightGBM 原始预测
lgb_pred = model.predict(test_X.reshape(1, -1))[0]
print(f"  LightGBM:     {lgb_pred:.8f}")
print(f"  Scalar vs LGB: diff={abs(scalar_result - lgb_pred):.2e}")
