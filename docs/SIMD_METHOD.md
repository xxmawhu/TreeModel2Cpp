# SIMD (AVX2) Forest Traversal 方法

## 概述

`method="simd"` 使用 AVX2 gather 指令实现 **8 棵树并行推理**（float）或 4 棵树并行推理（double）。所有树合并为平坦数组结构，通过 SIMD 寄存器同时遍历多棵决策树。

**状态**: 实验性

## 算法

### Forest Traversal

将 N 棵树按 8 棵（float）或 4 棵（double）一组分组，每组执行以下步骤：

```
1. 初始化 curr_nodes = {0, 0, ..., 0}  (所有树从根节点开始)
2. 循环 (最多 max_depth 次):
   a. 计算 active_mask: 哪些树还在内部节点 (curr_nodes >= 0)
   b. 全部到达叶子 → 跳出循环
   c. 安全化: 用 blend 将已到达叶子的 lane 置 0 (防止无效 gather)
   d. 双重 gather:
      - gather feature_ids[.safe_nodes] → f_idx
      - gather split_vals[safe_nodes] → splits
      - gather sample_features[f_idx] → f_vals  (第二次 gather)
   e. 比较: f_vals < splits → cmp_mask
   f. gather left_children / right_children
   g. 选择路径: next_nodes = blend(right, left, cmp_mask)
   h. 叶子保护: curr_nodes = blend(curr_nodes, next_nodes, active_mask)
3. 提取叶子索引: leaf_idx = -curr_nodes - 1
4. gather leaf_values[leaf_idx] → 水平求和 → 返回预测值
```

### 核心特性

| 特性 | 说明 |
|------|------|
| 并行度 | float: 8 路并行, double: 4 路并行 |
| 核心指令 | `_mm256_i32gather_ps` (双重 gather) |
| 数据布局 | 平坦数组: feature_ids[], split_vals[], left/right_children[], leaf_values[] |
| 余数处理 | 不足 8 棵树的最后一组使用 scalar if_else 回退 |
| 编译要求 | `-O3 -mavx2` |

### Feature Remapping (可选)

启用 `remap_features=True` 时，按特征使用频率重排序：
- 高频特征映射到 IDs 0-7 (单个 cache line, 64B)
- 减少特征值 gather 时的 cache miss
- 用户需手动重排输入特征向量

```python
gen = treemodel2cpp.SimdGenerator(remap_features=True, n_features=50)
gen.generate(trees, Path("model.hpp"))
remap = gen.get_feature_remap()

# 推理时重排特征
fv_remapped = [0.0] * 50
for orig_id in range(50):
    fv_remapped[remap[orig_id]] = fv_original[orig_id]
result = ml::predict(fv_remapped, 50)
```

## 使用方法

```python
import treemodel2cpp
import lightgbm as lgb

model = lgb.train(params, train_data, num_boost_round=100)

# 基本用法
treemodel2cpp.gen_header(model, save_path="model.hpp", method="simd")

# 带 feature remapping
gen = treemodel2cpp.SimdGenerator(namespace="ml", remap_features=True, n_features=50)
gen.generate(model_trees, Path("model.hpp"))
```

编译:
```bash
g++ -std=c++17 -O3 -mavx2 -o main main.cpp
```

## 性能测试

### 测试 1: 浅树基准 (50 trees, depth=5, 50 features, float)

**配置**: 3 runs × 5000 iterations, 200 samples, 随机数据, 打乱访问顺序

| 方法 | 编译选项 | 延迟 (ns) | vs if_else |
|------|---------|----------|------------|
| branch_free | `-Os` | **117.00** | **0.84x (最快)** |
| if_else | `-O3` | 138.59 | 1.00x |
| **simd** | `-O3 -mavx2` | **744.51** | **5.37x (慢)** |
| bool_opr | `-Os` | 1184.43 | 8.55x |

**结论**: depth=5 时 SIMD **比 scalar 慢 5.37x**。

### 测试 2: SIMD 编译标志效果 (100 trees, depth=5, 50 features)

| 方法 | -Os (ns) | -Os+SIMD (ns) | 变化 |
|------|----------|--------------|------|
| if_else | 406.92 | 454.36 | -11.7% (变慢) |
| branch_free | 3633.38 | 2366.74 | +34.9% (变快) |
| bool_opr | 4215.86 | 2936.96 | +30.3% (变快) |

**结论**: SIMD 标志对 if_else 无效甚至变慢，对 branch_free/bool_opr 提升 30-35%。

## 性能分析

### 为什么浅树上 SIMD 慢？

1. **Gather 开销**: 双重 gather (feature_index → feature_value) 每次迭代需要 2 次 gather 指令，延迟约 10-15 周期
2. **SIMD lane 浪费**: 50 trees / 8 = 7 组，最后一组仅 2 棵树，浪费 6 个 SIMD lane (75%)
3. **Scalar 路径极快**: depth=5 的 if_else 仅需 ~2.8 ns/tree，gather 开销无法被摊销
4. **循环开销**: SIMD 遍历需要 while 循环 + active_mask 测试，而 if_else 直接内联展开

### 理论最优场景

SIMD 方法在以下条件下可能优于 scalar:
- **深层树** (depth ≥ 10): 树遍历步数多，gather 开销被摊销
- **树数量为 8 的倍数**: 无 lane 浪费
- **大量特征**: gather 相比随机内存访问更有优势

## 精度

| 指标 | 值 |
|------|------|
| 与 if_else 最大差异 | 0.00 |
| 精度 | **精确** (无损) |

SIMD 方法是精确方法，与 if_else/branch_free 的预测结果完全一致。

## 与其他方法对比

| 特性 | if_else | branch_free | **simd** | oblivious_simd |
|------|---------|-------------|---------|----------------|
| 精度 | 精确 | 精确 | **精确** | 近似 |
| 并行度 | 1 | 1 | **8** | 8 |
| 浅树性能 | 2.8 ns/tree | 2.3 ns/tree | **14.9 ns/tree** | 4.5 ns/tree |
| 编译要求 | -Os | -Os | **-O3 -mavx2** | -O3 -mavx2 |
| 状态 | 推荐 | 推荐 | **实验性** | 大模型推荐 |

## 结论

`method="simd"` 在当前测试中**不推荐使用**:
- 浅树 (depth ≤ 5): 比 scalar 慢 5x，无优势
- 深层树待测试，但理论分析表明 gather 开销难以完全被摊销

**替代方案**:
- 小模型 (≤50 树): `branch_free` (精确，快)
- 大模型 (≥500 树): `oblivious_simd` (近似，快 2-10x)
- 需要精度的大模型: `branch_free` + `group_size` 合并优化
