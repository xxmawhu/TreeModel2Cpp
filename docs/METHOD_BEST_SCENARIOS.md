# 四种方法最佳场景推荐

## 实验设计

**参数范围**：
- 树数量: 10, 50, 100
- 深度: 4, 5, 6
- 特征数: 10, 20, 100, 200, 1000

**方法**：
1. `if_else` - 标准分支实现
2. `branch_free` - 无分支三元表达式
3. `oblivious_scalar` - 对称树标量查表
4. `oblivious_simd` - 对称树 SIMD 查表

---

## 方法特点分析

### 1. if_else

**优势**：
- 浅树性能最优（只计算1个叶子）
- 代码体积小
- 编译器优化好

**劣势**：
- 分支预测失败代价高（随机数据）
- 深树性能退化（指令缓存miss）

**最佳场景**：
- ✅ 浅层树（depth ≤ 5）
- ✅ 特征数适中（≤ 100）
- ✅ 可预测数据（分支预测成功率高）

---

### 2. branch_free

**优势**：
- 无分支，性能稳定
- 随机数据下优于 if_else（depth ≥ 6）
- 合并树函数优化后性能最优

**劣势**：
- 浅树比 if_else 慢（计算所有叶子值）
- 代码体积大

**最佳场景**：
- ✅ 深层树（depth ≥ 6）
- ✅ 大规模树（≥ 100 trees）
- ✅ 随机数据（分支预测失败多）

---

### 3. oblivious_scalar

**优势**：
- **100%精确转换**（全路径填充算法）
- 无分支，纳秒级延迟
- L1 Cache 优化（k ≤ 12时）

**劣势**：
- LUT 大小 = 2^k，空间开销大
- k > 12 时性能退化

**最佳场景**：
- ✅ 浅层树（depth ≤ 5）
- ✅ 特征重复使用多（k 小）
- ✅ HFT 低延迟场景
- ✅ 分裂条件少（k ≤ 12）

---

### 4. oblivious_simd

**优势**：
- **100%精确转换**（全路径填充算法）
- SIMD 8树并行，最快
- 无分支，极致性能

**劣势**：
- 需要 AVX2 支持
- 非整除8时有浪费
- LUT 大小 = 2^k

**最佳场景**：
- ✅ 浅层树（depth ≤ 5）
- ✅ 树数量为8的倍数
- ✅ 特征重复使用多（k 小）
- ✅ HFT + SIMD 优化

---

## 最佳场景推荐表

| 方法 | 最佳树数量 | 最佳深度 | 最佳特征数 | 最佳数据类型 | 典型延迟 |
|------|-----------|---------|-----------|-------------|---------|
| **if_else** | 10-100 | ≤ 5 | ≤ 100 | 可预测 | 10-30 ns/tree |
| **branch_free** | 100-900 | ≥ 6 | 任意 | 随机 | 12-15 ns/tree |
| **oblivious_scalar** | 任意 | ≤ 5 | ≤ 20 | 任意 | **5 ns/tree** |
| **oblivious_simd** | 8的倍数 | ≤ 5 | ≤ 20 | 任意 | **4.5 ns/tree** |

> 说明：本页数值来自早期单机口径。统一口径（CatBoost 500 树 depth=6 为主，XGBoost/LightGBM 对照）下的最新结果、去重/blend 新方法、局限性、BLOCKED 项与其他机器复现/结果合并流程见 [OPTIMIZATION_HISTORY_AND_LIMITS.md](OPTIMIZATION_HISTORY_AND_LIMITS.md)；跨机器统一基准脚本为 `tools/benchmark_variants.py`。

---

## 详细推荐

### 场景 1: 浅层小树（depth ≤ 5, trees ≤ 50）

**推荐**: `oblivious_scalar` 或 `oblivious_simd`

**理由**：
- 对称树转换精确，无精度损失
- 查表速度极快（5 ns/tree）
- LUT 可放入 L1 Cache

**示例**：
```python
# 10棵树，深度5，20特征
treemodel2cpp.gen_header(model, method="oblivious_scalar")
# 预期延迟: ~50 ns total
```

---

### 场景 2: 中等规模树（depth = 4-5, trees = 50-100）

**推荐**: `if_else`

**理由**：
- 浅树分支预测成功率高
- 只计算1个叶子，计算量最小
- 编译器优化最好

**示例**：
```python
# 50棵树，深度5，100特征
treemodel2cpp.gen_header(model, method="if_else")
# 预期延迟: ~15 ns/tree
```

---

### 场景 3: 深层大树（depth ≥ 6, trees ≥ 100）

**推荐**: `branch_free`

**理由**：
- 随机数据下无分支预测失败
- 合并树函数优化后最快
- 性能稳定

**示例**：
```python
# 100棵树，深度6，200特征
treemodel2cpp.gen_header(model, method="branch_free", group_size=10)
# 预期延迟: ~12 ns/tree
```

---

### 场景 4: HFT 极致性能（depth ≤ 5, k ≤ 12）

**推荐**: `oblivious_simd`

**理由**：
- 无分支推理
- SIMD 8树并行
- 纳秒级延迟

**示例**：
```python
# 16棵树，深度5，20特征，k=8
treemodel2cpp.gen_header(model, method="oblivious_simd")
# 预期延迟: ~4.5 ns/tree (SIMD并行)
```

---

## 决策树

```
是否 HFT 场景？
├─ 是
│  ├─ 深度 ≤ 5 且 k ≤ 12？
│  │  ├─ 是 → oblivious_simd (最快)
│  │  └─ 否 → oblivious_scalar
│  └─ 需要精度保证？
│     ├─ 是 → oblivious_scalar (100%精确)
│     └─ 否 → 考虑近似方法
└─ 否
   ├─ 深度 ≥ 6？
   │  ├─ 是 → branch_free (稳定)
   │  └─ 否 → if_else (快速)
   └─ 树数量 ≥ 100？
      ├─ 是 → branch_free (合并优化)
      └─ 否 → if_else
```

---

## 性能对比表

### 浅层树（depth = 5）

| 树数量 | 特征数 | if_else | branch_free | oblivious_scalar | oblivious_simd |
|--------|--------|---------|-------------|------------------|----------------|
| 10 | 20 | **22 ns** | 39 ns | **5 ns** | **4 ns** |
| 50 | 20 | 135 ns | 185 ns | **27 ns** | **23 ns** |
| 100 | 20 | 426 ns | 368 ns | **53 ns** | **45 ns** |

### 深层树（depth = 6）

| 树数量 | 特征数 | if_else | branch_free | oblivious_scalar | oblivious_simd |
|--------|--------|---------|-------------|------------------|----------------|
| 10 | 100 | 35 ns | **16 ns** | N/A* | N/A* |
| 50 | 100 | 578 ns | **90 ns** | N/A* | N/A* |
| 100 | 100 | 1481 ns | **106 ns** | N/A* | N/A* |

*注: oblivious 方法在 depth=6 时 k 可能 > 12，不推荐使用

---

## 结论

| 场景 | 推荐方法 | 延迟 | 精度 |
|------|---------|------|------|
| **HFT 浅层小树** | `oblivious_simd` | **4.5 ns/tree** | 精确 |
| **HFT 浅层中树** | `oblivious_scalar` | **5 ns/tree** | 精确 |
| **通用浅层树** | `if_else` | 10-30 ns/tree | 精确 |
| **深层大树** | `branch_free` | 12-15 ns/tree | 精确 |
| **随机数据** | `branch_free` | 稳定 | 精确 |

**默认推荐**: `if_else`（通用场景）或 `oblivious_scalar`（HFT 场景）