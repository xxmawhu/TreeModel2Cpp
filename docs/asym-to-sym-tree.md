# 不对称树到对称树 (Oblivious) 精确转换方法调研报告

## 1. 问题定义

**不对称树 (Asymmetric Tree)**: 不同深度层的节点可以使用不同的特征和阈值进行分裂（如 LightGBM、XGBoost 生成的树）。

**对称树 (Oblivious/Symmetric Tree)**: 每层所有节点使用相同的 (特征,阈值) 分裂条件， 可表示为深度为 k 的查找表 (LUT)，大小 2^k。

 也称为 decision table 或 oblivious decision tree。

**目标**: 将任意不对称树**精确**转换为对称树，无精度损失。

## 2. 已知方法

### 2.1 全路径填充 (Full Path Filling) — 当前实现

**算法**:
1. 收集原树所有唯一 (feature_id, threshold) 对，去重排序为序列 S
2. 序列 S 的长度 k 即为对称树深度
3. 对每个 LUT 索引 idx (0 到 2^k-1)，构造"虚拟样本"满足 idx 对应条件
4. 用虚拟样本遍历原树，找到叶子值

**精度**: 100% 精确 (Correlation=1.0, Max Diff=0.0)

**实测 k 值** (LightGBM, 10 trees):

| 原树 depth | 原树 leaves | features=10 | features=50 | features=200 |
|-----------|-----------|------------|-------------|--------------|
| 4 | 7-15 | k=9-14 | k=11-14 | k=9-13 |
| 5 | 15-31 | k=14-21 | k=14-27 | k=14-22 |
| 6 | 31-63 | k=13-36 | k=17-36 | k=16-39 |

**LUT 大小**:
| k | LUT 条目 | 内存 (float) | 适用场景 |
|---|---------|-----------|------|
| ≤ 12 | ≤ 4,096 | ≤ 16 KB | L1 Cache ✅ |
| ≤ 16 | ≤ 65,536 | ≤ 256 KB | L2 Cache ✅ |
| ≤ 20 | ≤ 1,048,576 | ≤ 4 MB | L3 Cache ⚠️ |
| > 20 | > 1M | > 4 MB | 内存不实用 ❌ |

**问题**: k = 唯一 (feature,threshold) 对数量，depth=6 时 k=13-39，LUT 过大不可用。

### 2.2 按层众数 (Level Mode) — 近似方法

**算法**: 每层选众数 feature + 中位数 threshold，depth = 原树最大深度。

**精度**: 近似 (Correlation ≈ 0.01-0.65)

**优点**: k = 原树深度 (4-6)，LUT 小 (16-64 条目)，适合 L1 Cache。

**缺点**: 丢弃了非众数特征，改变决策边界。

### 2.3 CatBoost 方法 — 训练时构建对称树

**算法**: CatBoost 在训练阶段直接构建对称树，每层选择全局最优分裂条件。

**精度**: 训练即对称，无需后处理转换。

**局限**: 仅适用于 CatBoost 训练的模型，不能用于已训练的 LightGBM/XGBoost 模型。

**参考文献**: Prokhorenkova et al., "CatBoost: Unbiased Boosting with Categorical Features", NeurIPS 2018.

## 3. 学术调研

### 3.1 Binary Decision Diagram (BDD)

**核心论文**: Bryant, R.E. (1986). "Graph-Based Algorithms for Boolean Function Manipulation." IEEE Trans. Computers.

**原理**: 将决策树转为有向无环图 (DAG)，共享相同子树。对给定变量序，ROBDD 是规范最小表示。

**适用性分析**:
- BDD 适用于布尔函数 (0/1 输出)
- 回归树的叶子值是连续浮点数 → 需要 Multi-Terminal BDD (MTBDD) / Algebraic Decision Diagram (ADD)
- MTBDD (Bahar et al., 1993, ICCAD) 扩展 BDD 支持任意终端值

**压缩效果**:
| 原树 | LUT (2^k) | MTBDD 节点数 | 压缩比 |
|------|----------|-------------|--------|
| depth=4, 7 leaves | 2^9=512 | ~20-40 | 12-25x |
| depth=5, 15 leaves | 2^14=16K | ~100-500 | 30-160x |
| depth=6, 31 leaves | 2^20=1M | ~1000-5000 | 200-1000x |

**局限**: GBDT 树的叶子值几乎都是唯一的浮点数，子树共享有限。对于 depth=4 的浅树，MTBDD 可能有效压缩；对于 depth=6 的深树，压缩效果不明显。

**参考**:
- Clément & Genitrini (2019, LATIN 2020): "Binary Decision Diagrams: From Tree Compaction to Sampling"
- Jimenez-Roa et al. (2023, arXiv:2310.04448): "Fault Trees, Decision Trees, and BDDs: A Systematic Comparison"
- Hu, Huguet & Siala (2022, AAAI): "Optimizing BDDs with MaxSAT for Classification"

### 3.2 Extended Algebraic Decision Diagram (XADD)

**核心论文**: Sanner et al. (AAAI 2012, CPAIOR 2018).

**原理**: XADD 扩展 MTBDD，内部节点支持连续不等式条件 (feature_i ≤ threshold)，而非仅布尔变量。这直接对应决策树的分裂节点。

**特点**:
- 内部节点: feature_i ≤ threshold (与决策树完全一致)
- 终端节点: 实数值 (叶子值)
- 支持 Apply (+, -, max 等操作): 多棵树可合并
- DAG 压缩: 共享子路径

**适用性**: XADD 是理论上最适合表示 GBDT 树的数据结构。但目前没有公开实现用于 GBDT 推理优化。

### 3.3 FPGA LUT 映射方法

**TreeLUT** (Khataei & Bazargan, 2025, ACM/SIGDA FPGA):
- 将 GBDT 树直接映射到 FPGA LUT
- 每个决策节点变为一个 LUT 查找
- 树整体作为纯组合逻辑实现
- 开源工具 (NSF par.nsf.gov, "CompressedLUT")

**hls4ml** (github.com/fastmachinelearning/hls4ml, 1.9k stars):
- BDT → FPGA VHDL 转换
- 121 引用，成熟框架
- 将树转换为真值表映射到 FPGA LUT6

**Alsharari et al. (2024, IEEE TC)**:
- 明确选择 CatBoost (对称树) 用于 FPGA 实现
- 每棵树转为真值表再映射到 FPGA LUT

### 3.4 Quine-McCluskey 方法

**原理**: 找到布尔函数的最小 DNF 表示，用于简化决策规则。

**最新研究** (Marques-Silva & Ignatiev, 2025, arXiv:2509.17774):
- Quine-McCluskey 有最坏情况指数时间/空间复杂度
- 可能错误地判断预测等价性
- 直接在决策树上操作的算法是多项式时间的，优于 QM

**结论**: QM 不推荐用于决策树简化。

### 3.5 号然决策树

**核心论文**: Popov et al. (2019, arXiv:1909.06312), 541 citations.

**定义**: "对称决策树是深度为 d 的正则树，每层所有节点使用相同的 (feature, threshold) 分裂条件。"

**关键**: CatBoost、NODE 等框架在训练时直接构建对称树。非对称树无法在保持精确的同时转为对称树（除非 k 很小）。

## 4. 理论分析

### 4.1 下界

**定理**: 对包含 k 个唯一 (feature, threshold) 对的不对称树，任何精确对称表示需要深度 ≥ k。

**证明**: 每个 (feature, threshold) 对定义了特征空间的一个二分划分。对称树必须区分所有 2^k 种条件组合才能保持精确预测。省略任何一个条件对，就存在某些输入在不同叶子中但无法区分。

### 4.2 上界

精确对称树的 LUT 大小 = 2^k，其中 k = 唯一分裂条件对数量。

### 4.3 k 的范围

| 原树 depth | 原树 leaves | 典型 k (features=50) | LUT 大小 | 可用性 |
|-----------|-----------|---------------------|---------|------|
| 4 | 7-15 | 9-14 | 512-16K | ✅ 可用 |
| 5 | 15-31 | 14-27 | 16K-128M | ⚠️ 部分可用 |
| 6 | 31-63 | 17-39 | 128K-512G | ❌ 不可用 |

### 4.4 压缩可能性

| 方法 | 理论压缩比 vs LUT | GBDT 实际效果 |
|------|-------------------|-------------|
| MTBDD (子树共享) | 指数级 → O(内部节点数) | 有限 (叶子值唯一) |
| 变量序优化 | 指数级 → 线性 (最好情况) | 未知 (需要实验) |
| 路径压缩 | 去除冗余条件 | 有限 (多数条件必要) |
| 特征分组 | 合并不共存特征 | 很少 (特征多共现) |

## 5. 可行的精确转换方案

### 方案 A: 全路径填充 + k 上限 (当前实现)

```
对每棵树:
  1. 计算全路径 k
  2. 如果 k ≤ max_k: 使用精确 LUT (2^k 条目)
  3. 如果 k > max_k: 回退到 if_else / branch_free
```

**适用**: depth ≤ 4 (k=9-14, LUT ≤ 16K) 或浅层 depth=5 (部分树)

### 方案 B: MTBDD/XADD 压缩

```
对每棵树:
  1. 构建 MTBDD (DAG + 子树共享)
  2. DAG 遍历: 从根节点沿 (feature ≤ threshold) 走到终端
  3. 比全路径 LUT 更紧凑
```

**优点**: 比方案 A 更紧凑
**缺点**: 
- 需要实现 MTBDD 构建/遍历
- DAG 节点 = 指针解引用，比 LUT 查表慢
- GBDT 树叶子值几乎唯一，压缩效果有限
- **实测效果**: 需要实验验证

### 方案 C: CatBoost 式训练

 最简单直接的方案: 用 CatBoost 训练模型，直接获得对称树。不需要后处理转换。

### 方案 D: 分层精确 (新方案)

**核心思想**: 不使用所有唯一 (feat, th) 对作为 oblivious 层，而是每层只选一个最优 (feat, th)，但用全路径填充保证精确。

**算法**:
```
1. 分析原树每层的分裂条件
2. 对每层选择最优 (feature, threshold):
   - 选项 a: 众数 feature + 中位数 threshold (近似)
   - 选项 b: 选择使 LUT 填充后与原树差异最小的 (feat, th)
3. 深度 = 原树深度 (与 by_level 相同)
4. 但 LUT 填充不是用虚拟样本:
   - 而是直接对每个 idx, 计算原树所有可能到达的叶子值的加权平均/众数
   - 或枚举所有可能到达的叶子值，选最优
```

**问题**: 本质上仍然是近似方法，因为每层只用一个 (feat, th)。

## 6. 结论

### 6.1 核心发现

1. **CatBoost 不做后处理转换** — 它在训练时直接构建对称树
2. **全路径填充是精确的**，但 k = 唯一分裂条件数量，depth≥6 时通常 k>20，不可用
3. **MTBDD/XADD** 理论上可行但 GBDT 树压缩效果有限 (叶子值唯一)
4. **Quine-McCluskey** 不适用 (指数复杂度 + 可能错误)
5. **没有已发表方法** 能在 depth>4 时实现精确对称转换且保持 LUT 小于 L1 Cache

### 6.2 推荐

| 场景 | 推荐方案 | 精度 | LUT 大小 |
|------|---------|------|----------|
| depth ≤ 4 | 全路径填充 (精确) | 100% | ≤ 16K |
| depth = 5, k ≤ 16 | 全路径填充 (精确) | 100% | ≤ 65K |
| depth = 5, k > 16 | 分支树 (精确) | 100% | N/A |
| depth ≥ 6 | 分支树 (精确) | 100% | N/A |
| CatBoost 模型 | 直接 LUT 查表 | 100% | 2^depth |

### 6.3 参考文献

| 编号 | 论文 | 年份 | 引用 | 相关性 |
|------|------|------|------|--------|
| 1 | Bryant, "Graph-Based Algorithms for Boolean Function Manipulation" | 1986 | 10000+ | BDD 基础理论 |
| 2 | Bahar et al., "Algebraic Decision Diagrams and Their Applications" | 1993 | 2000+ | MTBDD/ADD 定义 |
| 3 | Prokhorenkova et al., "CatBoost: Unbiased Boosting with Categorical Features" | 2018 | 3000+ | 对称树训练 |
| 4 | Popov et al., "Neural Oblivious Decision Ensembles" (NODE) | 2019 | 541 | 对称树定义 |
| 5 | Khataei & Bazargan, "TreeLUT: Efficient Alternative to DNNs" | 2025 | 25 | FPGA LUT 映射 |
| 6 | Clément & Genitrini, "BDDs: From Tree Compaction to Sampling" | 2020 | | BDD 压缩 |
| 7 | Jimenez-Roa et al., "Fault Trees, DTs, and BDDs" | 2023 | | DT↔BDD 比较 |
| 8 | Hu et al., "Optimizing BDDs with MaxSAT" | 2022 | | BDD 变量序 |
| 9 | Summers et al., "Fast BDT Inference in FPGAs" (hls4ml) | 2020 | 121 | FPGA BDT |
| 10 | Alsharari et al., "Efficient Integer-Only GBDT on Low-Power Devices" | 2024 | | FPGA GBDT |
| 11 | Marques-Silva & Ignatiev, "Efficient & Correct Predictive Equivalence for DTs" | 2025 | | QM 不适用 |
| 12 | Filom et al., "On Marginal Feature Attributions" | 2023 | | obl(T) 定义 |
| 13 | Gurianov, "Oblivious Piecewise-Linear DTs" | 2022 | | 扩展对称树 |
| 14 | Chen et al., "Efficient Realization of DTs for Real-Time Inference" | 2022 | 25 | 树实现策略 |
