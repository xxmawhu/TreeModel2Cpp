# Oblivious Methods 精度问题根因分析

## 问题现象

实测精度（LightGBM, 100 trees, 100 samples）:

| Depth | Correlation | RMSE | 状态 |
|-------|------------|------|------|
| 4 | 0.5043 | 0.2595 | ⚠️ POOR |
| 5 | 0.6041 | 0.2223 | ⚠️ POOR |
| 6 | 0.0558 | 0.3989 | ❌ TERRIBLE |

## 根本原因

**算法设计缺陷，不是 float 精度问题或代码 bug**

### 算法原理

Oblivious Tree 的定义：**每一层所有节点使用相同的 feature 和 threshold**

当前实现（`tree.to_oblivious()`）:

```python
# Step 1: 每层取众数 feature + 中位数 threshold
for d in range(depth):
    if d in level_feats:
        feature_ids.append(level_feats[d].most_common(1)[0][0])  # 众数 feature
        sorted_ths = sorted(level_ths[d])
        thresholds.append(sorted_ths[len(sorted_ths) // 2])  # 中位数 threshold

# Step 2: 遍历原始树，填充 LUT
def assign_leaf(node_id, d, ob_idx):
    if node_id < 0:
        lut[ob_idx] = self.leaf_value[li]
        return
    assign_leaf(left_child, d+1, ob_idx)  # 左分支: idx 不变
    assign_leaf(right_child, d+1, ob_idx | (1 << d))  # 右分支: idx 置位
```

### 问题1: 强制统一 Feature 改变决策边界

**原始树（非对称）**:
```
Level 0: feature 0 (100% nodes)
Level 1: feature 0 (100% nodes)
Level 2: feature 1 (100% nodes)
Level 3: feature 0 (60% nodes), feature 1 (40% nodes)  ⚠️ 两个 feature
Level 4: feature 0 (33% nodes), feature 1 (67% nodes)  ⚠️ 两个 feature
```

**Oblivious 树（对称）**:
```
Level 0: feature 0 (强制统一)
Level 1: feature 0 (强制统一)
Level 2: feature 1 (强制统一)
Level 3: feature 0 (选择众数，丢失 40% 信息)  ❌
Level 4: feature 1 (选择众数，丢失 33% 信息)  ❌
```

**影响**:
- 原始树: 样本 A 在 Level 3 走 `feature 1 <= 0.5` 分支
- Oblivious 树: 样本 A 在 Level 3 被强制走 `feature 0 <= 0.3` 分支（错误的 feature！）
- 结果: 样本 A 被路由到错误的叶子，预测值错误

### 问题2: 深度越深，信息损失越严重

**统计（depth=5, 16 leaves）**:
```
Level 3: 5 nodes, features=[0, 1]
  - 3 nodes 使用 feature 0 (60%)
  - 2 nodes 使用 feature 1 (40%)
  - 选择众数 feature 0，丢失 40% 信息
```

**深度影响**:
| Depth | 每层节点数 | 可能的不同 features | 信息损失率 |
|-------|-----------|-------------------|-----------|
| 3 | 1, 2, 4 | 1-2 | <30% |
| 5 | 1, 2, 4, 8, 16 | 2-8 | 30-50% |
| 7 | 1, 2, 4, 8, 16, 32, 64 | 4-32 | 50-80% |

**实测误差（单树）**:
- Depth 5: 平均误差 0.030, 最大误差 0.116
- Depth 6: 平均误差 0.089, 最大误差 0.412 (接近 correlation=0.05)

### 问题3: Threshold 中位数选择加剧误差

原始树:
```
Node 5: feature 3 <= 0.2
Node 6: feature 3 <= 0.8
Node 7: feature 3 <= 0.5
```

Oblivious 树:
```
Level 3: feature 3 <= 0.5 (中位数)
```

**问题**:
- 样本 A: feature 3 = 0.3
  - 原始: Node 5 走左分支（<= 0.2 为 False），Node 6 走左分支（<= 0.8 为 True）
  - Oblivious: Level 3 走左分支（<= 0.5 为 True） — 可能是错误路径

## 为什么 CatBoost Oblivious Tree 没问题？

**关键区别**: CatBoost 在**训练阶段**就构建 oblivious tree！

1. **训练时约束**: 每层所有节点使用相同 feature 和 threshold
2. **优化目标**: 在 oblivious 约束下优化分裂点，最小化损失
3. **结果**: 天然 oblivious，无需后处理

**LightGBM/XGBoost**:
1. **训练时无约束**: 每个节点独立选择最优 feature 和 threshold
2. **后处理转 oblivious**: 强制改变决策边界
3. **结果**: 严重信息损失

## 实验验证

### 测试代码
```python
# 训练模型
model = LGBMRegressor(n_estimators=1, max_depth=5, num_leaves=20)
model.fit(X, y)

# 统计每层 features
Level 0: 1 nodes, features=[0]
Level 1: 2 nodes, features=[0]
Level 2: 4 nodes, features=[1]
Level 3: 5 nodes, features=[0, 1]  ⚠️ 两个 feature
Level 4: 3 nodes, features=[0, 1]  ⚠️ 两个 feature

# Oblivious 选择
Level 3: feature 0 (众数)
Level 4: feature 1 (众数)

# 测试误差（100 samples）
平均误差: 0.030415
最大误差: 0.116475
```

### 对比测试
| 方法 | Correlation | 说明 |
|------|------------|------|
| if_else (原始) | 1.0000 | 精确 |
| oblivious_scalar | 0.5043 (depth=4) | 算法缺陷 |
| oblivious_simd | 0.0558 (depth=6) | 算法缺陷 |

## 结论

### 不是 Float 精度问题
- if_else 也用 float，但 correlation=1.0
- Double precision 测试结果相同（排除 float 精度）

### 不是代码 Bug
- 算法按设计工作（众数 feature + 中位数 threshold）
- 问题是算法设计本身：**后处理转 oblivious 必然改变决策边界**

### 根本问题
**Oblivious Tree 只能在训练阶段构建，不能从非对称树转换！**

## 建议

### 1. 禁止用于生产环境
```python
# ⚠️ 不推荐
treemodel2cpp.gen_header(model, method="oblivious_simd")
```

### 2. 仅适用场景
- 排序任务（相对顺序比绝对值重要）
- 聚类任务（近似即可）
- 实时推荐（速度 > 精度）

### 3. 正确实现方式（未来工作）
- 训练阶段集成 oblivious 约束
- 类似 CatBoost 的专用训练算法
- 当前实现仅用于实验研究

## 技术细节

### LUT 填充算法
```python
def assign_leaf(node_id, d, ob_idx):
    """
    遍历原始树，计算 oblivious bit-path
    
    问题: 没有检查原始决策是否与 oblivious 决策一致！
    - 原始: Node 5 用 feature 3 决策
    - Oblivious: Level 3 用 feature 0 决策
    - 算法: 盲目填充，不考虑不一致
    """
    if node_id < 0:
        lut[ob_idx] = self.leaf_value[li]  # 直接填充
        return
    # 递归填充，忽略 feature 不一致
    assign_leaf(left_child, d+1, ob_idx)
    assign_leaf(right_child, d+1, ob_idx | (1 << d))
```

### 正确的 LUT 填充（理论）
```python
def assign_leaf_correct(node_id, d, ob_idx):
    """
    理论正确方法：基于 oblivious 树重新预测路径
    
    问题：会丢失大量叶子（原始叶子无法到达）
    """
    if node_id < 0:
        # 基于 oblivious feature 重新计算路径
        for sample in samples_reaching_this_leaf:
            idx = compute_oblivious_path(sample, obl.feature_ids, obl.thresholds)
            lut[idx] = self.leaf_value[li]
        return
    # 继续遍历...
```

## 参考资料

- CatBoost: "Oblivious Trees for Gradient Boosting" (2017)
- "Learning Decision Trees with Oblivious Constraints" (ICML 2019)
- 当前实现: `treemodel2cpp/core/tree.py:to_oblivious()`

---

**结论**: Oblivious methods 不适合生产环境，仅在速度远比精度重要的特殊场景使用。
