# 高级方法详解

treemodel2cpp 支持多种实现方法，以下是不常用但可能适用于特定场景的方法。

## 方法总览

| 方法 | 延迟 (ns/tree) | 代码体积 | 数据体积 | 编译选项 | 精度 | AVX2 |
|------|---------------|---------|---------|---------|------|------|
| **oblivious_simd** | **2.15** | 极小 | 大 (LUT) | `-O3 -mavx2` | 精确 | 必须 |
| **oblivious_scalar** | **2.65** | 极小 | 大 (LUT) | `-O3` | 精确 | 否 |
| **if_else** | **3-30** | 大 | 无 | `-Os` | 精确 | 否 |
| **simd** | 7.45 | 大 | 小 | `-O3 -mavx2` | 精确 | 必须 |
| **bool_opr** | 28.79 | 中 | 无 | `-Os` | 精确 | 否 |

## oblivious_scalar — 对称树 LUT 查表

**原理**: 将树转为对称树 (每层统一分裂条件)，生成查找表 (LUT)。推理时按特征值组合索引 LUT，O(1) 查表。

```python
import treemodel2cpp

# 检查 k 值 (唯一 split 数)
k_values = treemodel2cpp.get_oblivious_k_values(model)
max_k = max(k_values)

if max_k <= 12:
    treemodel2cpp.gen_header(model, save_path="model.hpp", method="oblivious_scalar")
else:
    print(f"Max k={max_k}, oblivious methods not feasible")
```

**最佳场景**: CatBoost 原生对称树，或 LightGBM/XGBoost 树的 k ≤ 12 (LUT < 16 KB，适合 L1 Cache)。

**劣势**: 非 CatBoost 模型的 k 通常 12-46，LUT 过大。

编译:
```bash
g++ -std=c++17 -O3 -o main main.cpp
```

## oblivious_simd — 对称树 SIMD 并行查表

**原理**: 与 `oblivious_scalar` 相同的对称树转换，但用 AVX2 8 路并行查表和累加。

**性能**: **所有方法中最快** (2.15 ns/tree)

```python
treemodel2cpp.gen_header(model, save_path="model.hpp", method="oblivious_simd")
```

编译:
```bash
g++ -std=c++17 -O3 -mavx2 -o main main.cpp
```

**适用条件**: 同 `oblivious_scalar`，需要 AVX2 支持。

## if_else — 条件分支

**原理**: 每棵树生成独立的 `if-else` 递归函数，编译器内联展开。

| 指标 | 值 |
|------|-----|
| 延迟 (10树) | 2.29 ns/tree |
| 延迟 (100树) | 14.81 ns/tree |
| 延迟 (900树) | 30.16 ns/tree |

**最佳场景**: 小模型 (≤50树)。代码量小、编译快、无外部依赖。

**劣势**: 树数量增长时代码体积膨胀 → 指令缓存 miss → 延迟非线性增长。

```python
treemodel2cpp.gen_header(model, save_path="model.hpp", method="if_else")
```

编译:
```bash
g++ -std=c++17 -Os -o main main.cpp
```

## simd — AVX2 Forest Traversal

**原理**: 将所有树合并为平坦数组，用 AVX2 gather 指令同时遍历 8 棵树。

**状态**: **实验性**。浅树 (depth≤5) 比标量方法慢 (双重 gather 开销 > 并行收益)。

```python
# 可选: remap 特征 ID，高频特征映射到 0-7
treemodel2cpp.gen_header(model, save_path="model.hpp", method="simd", remap_features=True)
remap = treemodel2cpp.get_feature_remap()
```

编译:
```bash
g++ -std=c++17 -O3 -mavx2 -o main main.cpp
```

## bool_opr — 布尔乘法

**原理**: 计算所有叶子值的布尔乘积累加。与 `branch_free` 的区别是使用 `*` 运算符而非三元表达式。

**状态**: **不推荐**。延迟是 branch_free 的 2.6x，无任何优势。

---

## 方法选择决策流程

```
选择流程:
  1. CatBoost 对称树? → oblivious_simd (2.15 ns/tree, 最快)
  2. 检查 k 值: treemodel2cpp.get_oblivious_k_values(model)
     max(k) ≤ 12? → oblivious_scalar / oblivious_simd
  3. 树数量 ≥ 500 + AVX2? → soa (5.12 ns/tree)
  4. 树数量 50-500? → branch_free (12 ns/tree)
  5. 树数量 ≤ 50? → if_else (3-12 ns/tree)
```

## 性能对比

### 不同规模延迟对比 (depth=5)

| Trees | if_else (ns/tree) | branch_free (ns/tree) | soa (ns/tree) |
|-------|-------------------|----------------------|---------------|
| 10 | 3.52 | 39.3 | - |
| 50 | 11.55 | 37.1 | - |
| 100 | 14.81 | 10.63 | ~5 |
| 900 | 29.47 | 12.13 | 5.12 |

### float vs double

| 类型 | 延迟 (ns) | 差异 |
|------|----------|------|
| float | 424.19 | 基准 |
| double | 441.65 | +4.1% |

### Python vs C++ 加速比

| 树数量 | Python (μs) | C++ (μs) | 加速比 |
|-------|------------|---------|-------|
| 10 | 178.3 | 0.54 | 330x |
| 50 | 177.1 | 4.42 | 40x |
| 100 | 183.5 | 17.74 | 10x |