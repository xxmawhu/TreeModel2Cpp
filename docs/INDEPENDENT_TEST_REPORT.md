# 独立测试与改进建议报告

- 日期：2026-12-26
- 来源：Notion 用户评论（issue `b0d853f7-8cb4-4c43-8fa7-82d6349950d7`，comment `442a8c20-1f7e-81b9-a0c3-001d72000917`）
- 范围：独立核查 LightGBM / XGBoost / CatBoost 经 `gen_header` 与 `build_so` 转换后的预测正确性，记录问题、复现步骤、预期与实际结果；结合既有性能实验给出算法效率改进建议。
- 边界：只测试和记录，不修改生产实现。

## 结论

- 共执行 68 个用例：43 个 `PASS`、11 个 `REJECT_PASS`（校验拒绝路径全部按预期拒绝）、10 个 `FAIL`、4 个 `ERROR`。其中独立加载单个 `.so` 的功能、方法矩阵、批量与精度用例全部通过（误差 `0 ~ 6.08e-7`，远小于 `1e-4` 容差）。
- **新发现的高优先级问题**：同一进程加载多个生成的 `.so` 时，函数内静态叶表 `glv` 以 GCC `STB_GNU_UNIQUE` 符号导出，ELF 动态链接器跨 DSO 合并同符号，后加载的 `.so` 静默读取先加载 `.so` 的叶表，预测错误（实测最大误差 `0.8906`；单独加载误差 `1.85e-7`）。
- **实现缺陷**：三框架缺失值（NaN）路由错误、LightGBM 类别分裂错误、CatBoost 类别特征错误、CatBoost `scale_and_bias` 忽略 `scale`、LightGBM 多分类输出为各类 margin 之和、CatBoost 多分类解析报错、LightGBM `linear_tree` 忽略线性叶系数、单叶常数树 `soa` 生成代码编译失败、C++ `predict_batch` 向量重载空批量除零。
- **能力限制**：CatBoost 非 oblivious 生长策略（`Lossguide` / `Depthwise`）解析出 0 棵树后报 `No trees found in model.`；XGBoost 多分类 / 多输出显式抛 `ValueError`（按预期拒绝）。
- 效率建议见“算法效率改进建议”章节，已明确区分**已有结论**（文档已有实测数据）与**待验证假设**（附适用条件、预期收益、验证方法）。

![Independent functional test outcomes by framework](images/independent_test_outcomes.png)

![Maximum absolute prediction error of failing cases](images/independent_test_errors.png)

## 测试环境与口径

| 项目 | 实测值 |
|------|--------|
| CPU | AMD EPYC 7543 32-Core Processor（AVX2/FMA，无 AVX-512） |
| 编译器 | g++ 13.3.0（Ubuntu 13.3.0-6ubuntu2~24.04.1） |
| Python | 3.12.9（项目 `.venv`） |
| 树模型库 | lightgbm 4.6.0、xgboost 3.5.0、catboost 1.2.10 |
| 其他 | numpy 2.4.3、pandas 3.0.3、matplotlib 3.11.0、treemodel2cpp 0.3.0 |

口径：

- 容差 `TOL = 1e-4`，逐用例记录 `max_abs_err` 与超限样本数 `n_gt_tol`。
- 预期值统一取框架原始 margin / raw score：LightGBM `raw_score=True`、XGBoost `output_margin=True`、CatBoost `RawFormulaVal`。分类器验证的是转换后的 raw margin，不含 sigmoid / softmax。
- 测试数据：固定随机种子 `20261226`，500 行 6 列标准正态特征；回归/二分类/多分类使用同一份合成目标。每类评估取前 8、16 或 32 行（按用例标注）。缺失值夹具在训练特征中注入 20% NaN，评估行额外构造全 NaN、单列 NaN、两列 NaN；LightGBM 类别夹具 8 个类别放入第 0 列；CatBoost 类别夹具用 pandas `DataFrame(c, a, b)` 训练，预测时传 float 矩阵 `[c, a, b]`。
- 共享库预测在独立 spawned 子进程中加载并调用，避免单个测试结果被跨 `.so` 符号合并污染；多 `.so` 共存缺陷由独立用例 `multi_load_*` 在同一子进程内顺序加载两个 `.so` 显式测量。
- C++ 头文件测试由 `g++ -std=c++17` 编译单样本 `ml::predict`、原始数组批量 `ml::predict_batch(ptr, ...)` 与 `std::vector` 批量重载；常规用例用 `-O2 -mavx2`，空批量用例额外用 `-O0 -mavx2` 复现未定义行为。

## 测试矩阵与结果

| 分组 | 用例数 | 结果 | 覆盖内容 |
|------|--------|------|----------|
| `core` | 12 | 12 PASS | 三模型 regressor/binary 的 `.so`（`branch_free`）；三模型 `gen_header` 单样本与 `predict_batch` 原始数组/向量重载 |
| `methods` | 14 | 14 PASS | `auto`、`branch_free`、`if_else`、`soa`、`oblivious_scalar`、`oblivious_simd`、`oblivious_hybrid`、`oblivious_hybrid_blend`、`oblivious_hybrid_blend_regroup`、`oblivious_simd_blend_regroup`、`soa_dedup`、`soa_dedup_blend`、`cross_sample_simd`，以及 `merge_identical=False` 对照 |
| `cross_sample` | 11 | 11 PASS | `cross_sample_simd` 单样本；`predict_batch_cols` 列主序批量（`n_samples` = 1/7/8/9/15/16/17/20，`start=3`、`pad=5`）；LightGBM/XGBoost 小型模型 |
| `precision` | 2 | 2 PASS | `float_type='double'`（误差 `1.02e-8`）与 `accum_double=True`（误差 `1.31e-7`） |
| `edge` | 18 | 3 PASS、2 REJECT_PASS、9 FAIL、4 ERROR | NaN 缺失值、类别特征、CatBoost scale/bias、CatBoost grow_policy、多分类/多输出、LightGBM `linear_tree`、单叶常数树、头文件空批量 |
| `multi_load` | 2 | 1 PASS、1 FAIL | 同一进程顺序加载 `oblivious_simd` 与 `oblivious_simd_blend_regroup` 两个 `.so` |
| `validation` | 9 | 9 REJECT_PASS | `soa` 标量 ISA、`soa` double、`cross_sample_simd` double / accum_double、非法方法、非法 ISA、非法 float_type、错误 `.so` 后缀、`cstyle` + `accum_double` 等拒绝路径 |
| 合计 | 68 | 43 PASS、11 REJECT_PASS、10 FAIL、4 ERROR | |

失败与报错用例：

| record_id | 框架 / 形态 | 状态 | max_abs_err | 实际与预期摘要 |
|-----------|-------------|------|-------------|----------------|
| `edge_lgb_missing_nan` | LightGBM / 含 NaN 回归 | FAIL | 5.045 | 行 0-3 实际 `[2.49258, 1.82242, -5.3496]`，预期 `[-0.43538, -1.81396, -0.30468]`，14/16 超限 |
| `edge_xgb_missing_nan` | XGBoost / 含 NaN 回归 | FAIL | 3.440 | 实际 `[0.76133, 1.55825, -2.60198]`，预期 `[-0.51292, -1.71722, -0.18211]`，11/16 超限 |
| `edge_cat_missing_nan` | CatBoost / 含 NaN 回归 | FAIL | 3.721 | 实际 `[1.86439, 1.46508, -1.64952]`，预期 `[-0.02287, -1.73976, 0.5557]`，14/16 超限 |
| `edge_lgb_categorical` | LightGBM / 类别分裂 | FAIL | 3.377 | 实际 `[-3.4481, 3.04869, 0.75756]`，预期 `[-0.63362, 2.80321, 0.87436]`，16/16 超限 |
| `edge_cat_categorical` | CatBoost / 类别特征 | FAIL | 1.009 | 实际恒为 `0.498`（仅 bias），预期 `[1.50652, 0.498, 1.50652]`，10/16 超限 |
| `edge_cat_scale_bias` | CatBoost / `set_scale_and_bias(2.5, 1.25)` | FAIL | 3.612 | 实际 `1.78975 = sum + 1.25`，预期 `2.59937 = 2.5 * sum + 1.25`，16/16 超限 |
| `edge_cat_lossguide` | CatBoost / `grow_policy='Lossguide'` | ERROR | — | `parsed_trees=0`，`ValueError: No trees found in model.` |
| `edge_cat_depthwise` | CatBoost / `grow_policy='Depthwise'` | ERROR | — | `parsed_trees=0`，`ValueError: No trees found in model.` |
| `edge_lgb_multiclass` | LightGBM / 3 分类 | FAIL | 4.346 | 单标量输出等于 3 类 raw score 之和（与和值最大差 `5.375e-7`）；行 0 实际 `-3.7974`，预期 3 类 `[-1.5042, -2.1131, -0.1801]` |
| `edge_cat_multiclass` | CatBoost / 3 分类 | ERROR | — | `ValueError: Tree 0: split_feature has 7, expected 23` |
| `edge_lgb_linear_tree` | LightGBM / `linear_tree=True` | FAIL | 0.753 | 忽略 `leaf_coeff`/`leaf_const`，16/16 超限 |
| `edge_const_lgb_soa` | LightGBM / 常数单叶树，`soa` | ERROR | — | 生成头文件引用未声明的 `fi_d0`/`th_d0`，编译失败；`branch_free`/`if_else`/`oblivious_scalar` 通过（误差 0） |
| `hdr_empty_batch` | C++ 头文件 / 空向量批量 | FAIL | — | `-O0` 下 `predict_batch(vector, 0, out, 1)` 触发 SIGFPE（退出码 `-8`）；`-O1` 及以上 GCC 因除零未定义行为消除除零，未复现崩溃 |
| `multi_load_second_regroup` | 同进程两个 `.so` | FAIL | 0.891 | 先加载的 `oblivious_simd` 误差 `1.851e-7`；后加载的 `oblivious_simd_blend_regroup` 误差 `0.8906`，16/16 超限 |

## 问题详情

### 一、实现错误

#### 1. 多共享库同进程加载时叶表符号冲突（新发现）

- 复现：
  1. 同一 CatBoost 模型分别 `build_so(..., method='oblivious_simd')` 生成 `a.so`，`build_so(..., method='oblivious_simd_blend_regroup')` 生成 `b.so`。
  2. 在**同一个进程**中依次 `ctypes.CDLL('a.so')`、`ctypes.CDLL('b.so')`，分别调用 `predict` 预测同一 16 行样本。
- 预期：两个库独立工作，预测均与框架 `RawFormulaVal` 一致（单独进程加载时误差分别为 `1.851e-7`、`1.652e-7`）。
- 实际：先加载的 `a.so` 误差 `1.851e-7`；后加载的 `b.so` 误差 `0.8906`（16/16 超限）。
- 根因：`treemodel2cpp/generators/oblivious_simd_generator.py` 在外部链接的 `inline` 函数 `ml::predict` 内生成 `static const float glv[...]`（同处还有 `gfi`/`gth`）。GCC 将为该静态局部对象生成 `STB_GNU_UNIQUE` 符号；`nm -D` 实测两个 `.so` 均导出 `u _ZZN2ml7predictEPKfmE3glv`。ELF 动态链接器在进程内跨 DSO 统一该符号（即使 `ctypes.CDLL` 默认 `RTLD_LOCAL`），于是后加载的库使用先加载库的 `glv` 数据。`oblivious_hybrid_generator.py` 在子命名空间 `_tm2c_lut_k4` 中同样生成函数内静态 `glv`，机制相同。
- 影响：任一进程同时加载多个由本库生成的 `.so`（不同模型或不同方法/树重排）时，可能静默返回错误预测；测试进程若依次加载多个 `.so` 也会互相污染。
- 建议修复方向（未实施）：将函数内静态表移到匿名命名空间或文件作用域内部链接常量/`constexpr`，或对生成库使用 hidden 可见性；验收用 `nm -D` 确认无 `u` 符号，并在单进程内以两种加载顺序加载两个 `.so` 均通过误差门限。

#### 2. 三框架缺失值（NaN）路由错误

- 复现：在含 20% NaN 的特征上分别训练 LightGBM / XGBoost / CatBoost 回归模型，`build_so(..., method='branch_free')`，预测含 NaN 的前 16 行，与框架 raw score 比较。
- 预期：NaN 按各框架训练时学习到的缺失方向路由；实际三框架误差分别为 `5.045` / `3.440` / `3.721`，14/16、11/16、14/16 样本超限。
- 根因：`treemodel2cpp/core/parser.py` 未解析各框架的缺失值元数据：LightGBM 文本模型的 `decision_type`（含 `default_left` 与 missing type 编码）、XGBoost JSON 节点的 `missing` 字段、CatBoost JSON `features_info.float_features[].nan_value_treatment`（实测 `"AsFalse"`）均被忽略；生成 C++ 用普通浮点比较，NaN 比较恒假，走固定一侧。

#### 3. LightGBM 类别分裂（categorical split）未实现

- 复现：`lgb.Dataset(X, label=y, categorical_feature=[0])` 训练 regression，`build_so(method='branch_free')`，预测前 16 行。
- 预期：按 `cat_boundaries` / `cat_threshold` 的类别集合判定；实际误差 `3.377`，16/16 超限。
- 根因：`_parse_lightgbm_string` 只读取 `split_feature` / `threshold` 等数值分裂字段，未读取 `decision_type=1` 的类别分裂及 `cat_threshold`、`cat_boundaries`，将类别分裂当作普通数值阈值比较。

#### 4. CatBoost 类别特征未实现

- 复现：`CatBoostRegressor(cat_features=[0]).fit(DataFrame(c, a, b), y)`，`build_so(method='branch_free')`，以 float 矩阵 `[c, a, b]` 预测前 16 行。
- 预期：输出随类别特征变化，行 0-2 预期 `[1.50652, 0.498, 1.50652]`；实际恒为 `[0.498, 0.498, 0.498]`（仅 bias），误差 `1.009`，10/16 超限。
- 根因：CatBoost 解析器只读取 `FloatFeature` 与 `float_feature_index` 数值分裂；类别特征对应的 one-hot / CTR 分裂未解析，生成的预测器退化为只加 bias。

#### 5. CatBoost `scale_and_bias` 忽略 `scale`

- 复现：训练 CatBoost 回归模型后调用 `model.set_scale_and_bias(2.5, 1.25)`，`build_so(method='branch_free')`，比较 `RawFormulaVal`。
- 预期：`2.5 * tree_sum + 1.25`（行 0 预期 `2.59937`）；实际 `tree_sum + 1.25`（行 0 实际 `1.78975`），误差 `3.612`，16/16 超限。
- 根因：`_parse_catboost` 读取 `scale_and_bias` 时仅取 `bias` 写入 `self.base_score`（`parser.py` 第 522-528 行），未读取或应用 `scale`。

#### 6. LightGBM 多分类输出语义错误

- 复现：`lgb.train(objective='multiclass', num_class=3)`，`build_so(method='branch_free')`，预测前 8 行，与 `raw_score` 形状 `(8, 3)` 比较。
- 预期：需要 3 类 margin；当前标量 API 至少应显式拒绝多分类模型。实际返回单个标量，且等于 3 类 raw score 之和（与和值最大差 `5.375e-7`）；与类别 0 的最大误差 `4.346`。
- 根因：解析器把所有迭代树按单一加法树展开，生成器只输出标量；未识别多分类树分组，也未拒绝。

#### 7. CatBoost 多分类解析报错

- 复现：`CatBoostClassifier(loss_function='MultiClass', iterations=3, depth=3)`，`build_so(method='branch_free')`。
- 预期：支持三类输出或显式拒绝多分类；实际抛 `ValueError: Tree 0: split_feature has 7, expected 23`。
- 根因：该模型 JSON 的 `oblivious_trees[0].leaf_values` 长度为 `24 = 3 类 × 2^3`，解析器按单输出 oblivious 树假设 `depth=3 → 7` 个内部节点，但把 `num_leaves=24` 传入 `TreeData`，校验要求 `split_feature` 长度 `23`，两者不一致；多分类叶值按类别拼接未拆分。

#### 8. LightGBM `linear_tree` 线性叶系数被忽略

- 复现：`lgb.train(objective='regression', linear_tree=True)`，`build_so(method='branch_free')`，比较 `raw_score`（模型含 `leaf_coeff` / `leaf_const`）。
- 预期：叶节点输出 `leaf_const + leaf_coeff · x`；实际仅使用常量叶值，误差 `0.753`，16/16 超限。
- 根因：LightGBM 文本解析只读取 `leaf_value`，未读取或生成线性叶项。

#### 9. 单叶常数树 `soa` 生成代码编译失败

- 复现：常标签 `y=2.5` 训练 LightGBM（两棵树均退化为单叶），`build_so(method='soa')`。
- 预期：单叶常数树可转换，或给出明确的不支持提示；实际 `RuntimeError: All compilation flag candidates failed for method='soa'`。生成头文件引用未声明的 `fi_d0`/`th_d0`（g++ 报 `not declared in this scope`）。
- 对照：同一模型 `branch_free`、`if_else`、`oblivious_scalar` 均通过，误差 `0`。
- 根因：`soa` 生成器对零深度/无有效分裂层的树未生成 `fi_d0` / `th_d0` 数组声明，但主循环仍引用它们。

#### 10. C++ 头文件 `predict_batch` 向量重载空批量除零

- 复现：`gen_header(lgb_reg, method='branch_free')`，用 `g++ -std=c++17 -O0 -mavx2` 编译调用 `std::vector<float> f; std::vector<float> out; ml::predict_batch(f, 0, out, 1);` 的程序。
- 预期：对 0 个样本返回空结果或显式报错，不崩溃；实际 `-O0` 下触发 SIGFPE（`returncode=-8`）。
- 根因：`treemodel2cpp/core/generator.py` 第 141 行向量重载生成 `features.size() / n_samples`，`n_samples=0` 时整数除零。该行为属 C++ 未定义行为：`-O1`/`-O2`/`-Os`/`-O3` 下 GCC 将除零路径消除，因此仅在 `-O0` 稳定复现；其他优化级别仍不能视为安全约定。

### 二、能力限制

- **CatBoost 非 oblivious 生长策略**：`grow_policy='Lossguide'` 与 `grow_policy='Depthwise'` 模型 JSON 不含 `oblivious_trees`（对称树数组），当前解析器仅读取 `oblivious_trees`，得到 0 棵树后抛 `ValueError: No trees found in model.`。该行为是显式失败而非静默错误输出，但错误信息未指出“仅支持 oblivious 对称树 / grow_policy 不受支持”，且模型无法转换。若需要支持，应解析 CatBoost 一般树结构并生成遍历/DAG 预测器。
- **XGBoost 多分类 / 多输出（按预期拒绝）**：`edge_xgb_multiclass` 与 `edge_xgb_multioutput` 均抛出 `ValueError: XGBoost multi-target base_score is not supported`，记为 `REJECT_PASS`。当前标量 API 不支持多输出，拒绝路径符合预期；但错误信息只提到 `base_score`，建议明确提示“多分类/多目标模型不受支持”。

### 三、已排除 / 通过项

- 校验拒绝路径 9 项全部 `REJECT_PASS`：`soa` 标量 ISA、`soa` + `double`、`cross_sample_simd` + `accum_double`、`cross_sample_simd` + `double`、非法方法、非法 `target_isa`、非法 `float_type`、非 `.so` 后缀、`cstyle` + `accum_double`。
- `float_type='double'` 与 `accum_double=True` 均通过，误差 `1.02e-8` / `1.31e-7`。
- `merge_identical=False` 与默认 `True` 预测一致（误差 `1.85e-7`），未观察到行为差异。
- `cross_sample_simd` 列主序批量接口在 `start=3`、`pad=5`、`n_samples=1/7/8/9/15/16/17/20` 全部通过（误差 `2.93e-8 ~ 6.08e-7`）。

## 复现方式

在项目根目录执行：

```bash
cd /ai/system-common-library/treemodel2cpp
.venv/bin/python scripts/independent_test.py
```

产物：

- 机器可读结果：`.var/independent_test/results.json`（含每个用例的 `status`、`max_abs_err`、`n_gt_tol`、`detail`、`repro`、`framework`、`model_form`、`interface`、`method`）。
- 图表：`docs/images/independent_test_outcomes.png`、`docs/images/independent_test_errors.png`。
- 日志：`./log/independent_test.YYYYMMDDTHH.log`（按小时轮换）。

本机复现前置：`.venv` 已安装 lightgbm 4.6.0、xgboost 3.5.0、catboost 1.2.10、pandas、numpy、matplotlib、loguru 与本项目；`g++` 13+ 可用；测试临时文件写在 `.var/independent_test/`。

## 覆盖缺口 / 未测项

- 本机 CPU 无 AVX-512，`target_isa='avx512'` 的运行时执行与 16 通道结果未在本机实测（只测了 `avx2`/`auto` 与标量拒绝路径）；历史 Ice Lake 数据来自项目既有文档。
- `target_isa='scalar'` 的正向预测（非拒绝路径）与 `cstyle=True` 的 C 头文件正向预测未纳入本次测试矩阵；仅覆盖拒绝路径。
- 未覆盖旧版 LightGBM/XGBoost 文本 dump 回退路径、线程数 `n_threads>1` 的实际并发行为、`group_size` 全取值、极大模型（百万节点）内存/编译时间。
- 未对模型预测分布/类别概率（sigmoid/softmax 后）单独验证，全部用例以 raw margin 为口径。
- 多 `.so` 冲突用例只测了 `oblivious_simd` 与 `oblivious_simd_blend_regroup` 一组；`nm -D` 显示任何含函数内静态 `glv` 的 `.so` 均受同一机制影响，未逐一枚举所有方法组合。

## 算法效率改进建议

以下数据均引用项目既有文档 `docs/OPTIMIZATION_HISTORY_AND_LIMITS.md` 的实测结果（同机同口径 ns/tree，非本次新增 benchmark）。本机实测环境为 AMD EPYC 7543（Zen3，AVX2/FMA，无 AVX-512），g++ 13.3.0；文档中的 AWS 数据来自 Ice Lake（Xeon Platinum 8375C，g++ 15.2.0）。跨机绝对延迟不可直接排名，只能同机同口径比较。

### 已有结论（文档已有实测证据，可直接采用或已在生产实现）

| 结论 | 已有实测证据 | 适用条件 / 备注 |
|------|--------------|-----------------|
| 默认使用构建期微基准 `auto`，不写死全局最快方法 | E7：旧配置静态 auto 最大遗憾 3.253；接入 `auto_bench` 后真实模型遗憾 LightGBM 1.0/1.0/1.006、CatBoost 1.0、XGBoost 3.043→1.0；深度 6 重测 `auto` 遗憾 1.000/0.996/1.000 | 目标 CPU/编译器/负载差异会改变方法排序（XGBoost Zen3 `soa` 5.150 vs AWS `branch_free` 5.410）；必须目标机实测 |
| CatBoost 对称树优先 `oblivious_simd_blend_regroup`（同 k）或 `oblivious_hybrid_blend_regroup`（混合 k） | 深度 6 500 树：Zen3 `oblivious_simd_blend_regroup` 1.122/1.222、`oblivious_hybrid_blend_regroup` 1.122/1.222，AWS 原生 0.986/1.054；`oblivious_simd` 3.146（Zen3）/2.144（AWS），`branch_free` 8.356（Zen3） | 要求 max k ≤ 20、SIMD 目标、float32；混合 k 走 hybrid 避免补齐到 max k（混合 250 k=4 + 250 k=6：hybrid 1.262 vs simd 1.404，只读 92,300 B vs 141,636 B） |
| 非对称树优先 `soa`（深度浅、填充率低时 `auto` 选型） | 深度 6：XGBoost Zen3 `soa` 5.150/5.950（`branch_free` 8.016/18.554，AWS `branch_free` 5.410/15.402）；LightGBM Zen3 `soa` 5.110/6.212（`branch_free` 14.546/19.236，AWS `soa` 6.764/6.978）；XGBoost/LightGBM depth 6 max k=33/23，`oblivious_simd*` unavailable | `soa` 要求 depth ≤ 12、float32、AVX2；只读字节与 `2^max_depth` 有关（CatBoost/XGBoost/LightGBM depth 6 均 285,760 B）；只读体积/I-cache 受限时选 `branch_free`（21~36 KiB） |
| 特征供给用预广播 + 静态 `vblendvps` 掩码，替代 gather/标量插入 | E1：CatBoost p50 3.166 → 1.622（regroup 后 1.202），p99 17.474 → 10.780（regroup 后 6.572），`.rodata` 151,872 → 141,920（regroup 后 138,656）；LUT gather 三变体实测 1.162~1.222 均慢于现状 1.122 | 仅对 blend 特征供给路径生效；`soa`/`soa_dedup`/`soa_dedup_blend`、标量 LUT、gather 路径不受益 |
| 树亲和度重分组（`blend_regroup`）减少同组 distinct 特征与 blend 次数 | CatBoost depth 6：blend 操作 1224 → 542（-55.7%），d 均值 4.29 → 2.46；depth 4/8/10 降幅 55.4%~59.7%；合成特征池 2~32 降幅 35.8%~86.6%；只减少约数 KB 代码常量，不减少 LUT 表 | 要求 SIMD + float32 + k≤20；重排改变 float32 求和顺序，实测 569 样本误差 2.79e-6~3.99e-6、`n_gt_1e4=0`；需逐位一致时用原顺序方法 |
| 向量叶累加已产品化 | 深度 6 CatBoost `oblivious_simd_blend_regroup`：p50 1.122 → 1.002，对象指令 4,140 → 2,447（向量 3,141 → 2,357，非向量 999 → 90），误差 1.353e-6，`n_gt_1e4=0` | float32 + SIMD + `accum_double=False`；`accum_double=True` / double 保持标量累加 |
| 跨样本批量用 `cross_sample_simd`，批量 ≥16 时吞吐显著提升 | E4 合成 1000 树：批量 ≥16 时较 `soa` 快 4.6~5.7 倍（depth 6/10）；`predict_batch_cols` 8 通道已产品化 | 单样本延迟与 SoA 接近或更低；不进入单样本 `auto`；列主序批量接口，尾样本标量；AVX-512 16 通道只在 depth 10 批量 ≥16 快 1.42~1.54 倍，depth 6 慢 1.01~1.15 倍，`auto` 固定 8 通道 |
| 双精度累加作为可选精度/延迟折中 | `accum_double=True` 误差 8.444e-8，延迟增加约 5%~10%（CatBoost `oblivious_simd` 3.146 → 3.466 ns/tree）；`partial4` 空闲核 p50 3.186、p99 3.368，误差 1.943e-6，但未产品化 | 误差要求严于 1e-5 时显式开启；默认保持 float32 |
| 已实测无收益/已淘汰方向（避免重复投入） | 16/32 树组静态统计未过判据、同机 ymm16/zmm16 未快于 ymm8；LUT gather 三变体、索引链优化、组间交错、两层级合并索引（p50 1.082 但 p99 2.244）无收益；uint16/int16 量化误差 2.344e-4~2.504e-4 超门限；近似路线（截断深度/尾部）误差 0.763~3.147e-2；节点阈值编号化只读降 27%~31% 但 p50 升 19.8%~22.7%；标量量化/定点 Q24 有翻转；多线程森林切分仅在特定大森林不绑核配置改善 p99（1000 树 N=2 1.55 倍、5000 树 N=4 1.83 倍），绑核组全部恶化，不设默认 | 交叉样本 AVX-512 16 lane 与 `source` 单样本 16 通道分别受深度/覆盖树数影响；所有结论仅在同机同口径成立 |
| 尾延迟优化先隔离 SMT/调频干扰 | E5：兄弟核空闲使 CatBoost p99 从 16.932 降至 3.786、max 877.566 → 77.546；预热 200→2000 几乎无改善；AWS 关闭 SMT 差异 <1% | 本机为共享高负载主机，p99/max 受兄弟核干扰；测量需记录兄弟核忙占比或使用空闲核；硬件 PMU 当前不可用（`perf_event_paranoid=4`，AWS Nitro 无 CPU PMU） |

### 待验证假设（尚未在现有文档实测，需独立实验确认）

| 假设 | 适用条件 | 预期收益（基于现有证据的推论，非承诺） | 验证方法 |
|------|----------|----------------------------------------|----------|
| H1：对每个样本预提取并按特征 id 广播一次“去重特征向量”，在后续所有树组和层间复用（而非每个 8 树组每层重新 broadcast/gather） | 特征池小、跨树跨层特征重复多的模型（CatBoost 对称树、合成池 2~16）；特征数 × 4 B 可放入 L1 或少量向量寄存器 | 旧基线消融“特征向量换常数”p50 0.760（较 1.122 降 32.3%），新基线特征供给消融占 20.2%，所以特征供给仍是可观上界；若复用能消除重复广播且避免寄存器溢出，可能有两位数百分比 p50/p99 收益 | 在 `.var` 生成实验变体，对比现行 `oblivious_simd_blend_regroup`：CatBoost depth 4/6/8/10 与合成池 2/4/8/16/32；用 `objdump` 检查 spill/加载指令，记录 p50/p99 3 次重复中位数、`.rodata`、`max_abs_err` 与 `n_gt_1e4=0`；仅当收益超出重复区间且无 spill 恶化才提议产品化 |
| H2：减少 LUT 索引/叶表访问的地址计算与标量指令开销（向量叶累加后非向量指令 90 条；新基线索引消融占 28.1%，旧基线索引换常数 p50 0.620 降 44.7%） | 所有 `oblivious_simd*` / `oblivious_hybrid*` LUT 路径；树组数多、`glv` 表大时更明显 | 索引链仍是主要开销之一；预生成每组基址偏移/常量步长或用编译期常量子表指针减少标量地址运算，理论上可接近索引消融上界的一部分（实际取决于编译器强度削减，须实测） | 生成变体后用 `objdump -d --no-show-raw-insn` 对比非向量指令数与形状；在 CatBoost 500 树 depth 6 与混合 k 250+250、XGBoost/LightGBM depth 6 测 p50/p99/误差；目标是 p50 降幅超过 3 次重复区间且不增加 `.rodata` 超 256 KiB 预算，保留 `accum_double` 与 `merge_identical` 行为一致 |
| H3：为 XGBoost/LightGBM depth 6 等非对称模型增加“顶部浅层对称化 + 剩余子树遍历”的混合 LUT（不只 k≤12 整棵对称树才进 LUT） | 深度 ≤8、填充率 <0.5 的非对称森林（当前 XGBoost depth 6 仅 2/500、LightGBM 仅 20/500 棵树进入 k≤12 LUT，其余全部走遍历，延迟被遍历主导） | 文档已有 `soa` 5.15/5.11 ns/tree 与 hybrid 遍历 8~14 ns/tree 的差距；若顶层 2~3 层可共享 LUT 或条件去重，减少每样本遍历层数，目标 p50 接近 `soa` 而不增加过多只读字节 | 先在完整 depth 6 模型上统计各深度层条件重复率与各子树高位可共享比例；实现原型评估只读字节（≤256 KiB）、`max_abs_err`、p50/p99 与 `soa`/`branch_free` 对比；用合成深树与真实模型交叉验证，逐位一致场景保留原方法 |
| H4：批处理 API 将 `cross_sample_simd` 纳入按批量大小自适应的构建期选型（当前 `auto` 只按单样本基准选型，`cross_sample_simd` 需显式指定） | 调用方批量 ≥16（服务批推理/回测），模型可为 depth 6 非对称树或 500+ 树森林 | E4 合成 1000 树批量 ≥16 时 `cross_sample_simd` 比 `soa` 快 4.6~5.7 倍；真实 depth 6 模型的批量吞吐可能仍有显著收益，同时单样本延迟不劣于 `branch_free`/`soa` | 在真实 CatBoost/XGBoost/LightGBM depth 6 模型上分别测 `predict_batch_cols`（`n_samples` = 1/16/100/500）相对 `soa`/`branch_free` 的 ns/sample 与误差；检查 `.so` 大小、编译时间、列主序调用成本；确认单样本延迟不回退超过 3 次重复区间后再定义选择规则 |
| H5：大森林（≥1000~5000 树）在充足且不绑定的多核上提供可选自适应多线程预测，而非默认开启 | 单模型树数 ≥1000、调用方允许多核且不强制绑核（S7 中 1000 树 N=2 不绑核 p99 改善 1.55 倍、5000 树 N=4 改善 1.83 倍；绑核组恶化） | 仅在满足树数与核数条件时改善 p99/批量吞吐，避免小森林线程开销与绑核抖动；预期收益有限且对调度敏感，必须按目标环境阈值化 | 扩展现有 S7 口径：500/1000/5000 树 × N=1/2/4/8 × 绑核/不绑核 × 批/单样本，每格 3 次重复，记录 p50/p99/max 与线程创建/同步开销；只有在目标机器稳定超过重复区间且不绑核场景跨环境复现才考虑可选参数，保持默认单线程 |

补充：H1~H5 中涉及 Ice Lake / AVX-512 的新增复测当前 **BLOCKED**：本机无 AVX-512，历史测试节点 `ubuntu@3.115.14.3` 当前 SSH/443 不可达且无 AWS 凭据；解锁需可访问的 AVX-512 节点或恢复网络/凭据。H5 的核数/绑核测试可在本机多核完成，无需外部节点。

## 与既有文档的关系

- 本次独立测试未修改 `treemodel2cpp/` 生产代码；缺陷清单应作为后续修复与回归用例输入（`plan/` 与 issue 记录）。
- 效率章节仅整理和引用 `docs/OPTIMIZATION_HISTORY_AND_LIMITS.md`、`docs/METHOD_BEST_SCENARIOS.md` 已有实测数据，并给出待验证假设；未新增 benchmark 运行，避免把未验证估计写成结论。
- 本报告对应测试脚本：`scripts/independent_test.py`；结果 JSON 与图表可由上述复现命令重新生成。

## 2026-12-30 QA 0.3.0 失败案例核对

- 核对来源：QA 项目 `check-treemodel2cpp` 报告 `reports/treemodel2cpp-qa-report-20261230.md`（Notion 页面 `TreeModel2Cpp 独立功能测试 QA 报告`，id `446a8c20-1f7e-816e-8665-ee5faa385386`），被检版本 treemodel2cpp 0.3.0（安装版 `__version__="0.3.0"`，git HEAD `372942c`）。
- QA 结果：128 例 × 3 次重复全部稳定；PASS 102、REJECT_PASS 11、FAIL 11、ERROR 4。15 条失败/报错与本报告已记录的 10 类机制逐条对应，无新增问题类别：

| QA record_id | 对应本报告既有问题 | QA 实测最大误差 / 现象 |
|--------------|--------------------|------------------------|
| `multi_load_a_then_b_second`、`multi_load_b_then_a_second` | 1. 多共享库同进程叶表符号冲突 | 后加载库 1.91098、1.81636（16/16 超限）；`nm -D` 两库均含 `u _ZZN2ml7predictEPKfmE3glv` 等 `STB_GNU_UNIQUE` 符号 |
| `edge_lgb_missing_nan`、`edge_xgb_missing_nan`、`edge_cat_missing_nan` | 2. 三框架 NaN 路由错误 | 5.05856、3.88145、3.69702（11/16、11/16、14/16 超限） |
| `edge_lgb_categorical`、`edge_cat_categorical` | 3. LightGBM/CatBoost 类别特征未支持 | 2.79546、1.23652（15/16、16/16 超限） |
| `edge_cat_scale_bias` | 5. CatBoost `scale_and_bias` 忽略 `scale` | 2.70901（16/16 超限） |
| `edge_cat_lossguide`、`edge_cat_depthwise` | 二能力限制：非 oblivious 生长策略 | `ValueError: No trees found in model.` |
| `edge_lgb_multiclass` | 6. LightGBM 多分类输出类别和 | 4.12557（8/8 超限，实际为各类 margin 之和） |
| `edge_cat_multiclass` | 7. CatBoost 多分类解析报错 | `Tree 0: split_feature has 7, expected 23` |
| `edge_lgb_linear_tree` | 8. LightGBM 线性树忽略叶系数 | 0.595139（16/16 超限） |
| `edge_lgb_const_soa` | 9. 单叶常数树 `soa` 编译失败 | `All compilation flag candidates failed for method='soa'` |
| `edge_hdr_empty_batch_O0` | 10. 头文件空批量向量重载除零 | `returncode=-8`（SIGFPE） |

- 数值差异说明：QA 随机种子为 `20261230`、XGBoost 3.2.0，本报告随机种子为 `20261226`、XGBoost 3.5.0，因此同类缺陷的具体误差数值不同，但失败用例、机制与代码路径一致。
- 0.3.0 代码核对（只读）：
  - `treemodel2cpp/core/parser.py` 中未解析 LightGBM `decision_type`/`default_left`、XGBoost JSON 节点 `missing`、CatBoost `nan_value_treatment`；生成 C++ 使用普通浮点比较，NaN 比较恒假。
  - `treemodel2cpp/generators/oblivious_simd_generator.py` 第 236 行外部链接 `inline predict` 内第 259~261 行生成 `static const gfi/gth/glv`；`oblivious_hybrid_generator.py` 在子命名空间 `_tm2c_lut_k*` 内同样生成函数内静态 `glv`；编译产物 `nm -D` 中 `mm_oblivious_simd_*.so`、`mm_oblivious_hybrid*.so` 均含 `u` 符号，`mm_branch_free_*.so`、`mm_oblivious_scalar_*.so` 不含 `u` 符号。
- 受影响使用场景与临时使用限制已写入根目录 `README.md`「已知缺陷与临时使用限制（0.3.0）」：多 `.so` 单进程加载改为进程隔离；含 NaN 输入强制 fail-closed 校验；类别特征/自定义 scale/多分类/linear_tree 模型限制使用；`soa` 单叶常数树换方法；空批量显式判空；非 oblivious CatBoost 仅显式报错。
- 后续处理：低优先级，本次不修改实现；后续优先修复静默错误（多库符号冲突、NaN 路由），再处理类别特征、scale_and_bias、多分类、linear_tree 与边界问题。任一修复发布新版本后，由 QA 按同一 128 例套件（3 次重复）复验：15 条失败/报错用例应转为 PASS 或 REJECT_PASS，多库双向加载误差 ≤ 1e-4 且 `nm -D` 无 `u` 符号，NaN 三框架误差 ≤ 1e-4 且 `n_gt_tol=0`，全量回归通过；复验结果回写 QA 报告与本项目页面后闭环。

## 2026-12-31 0.3.1 修复与 QA 复验记录

- 版本：`treemodel2cpp 0.3.1`（`pyproject.toml` 与 `__version__` 已同步）。
- 修复范围：多共享库 `STB_GNU_UNIQUE` 符号冲突、三框架 NaN 缺失路由、LightGBM/CatBoost 类别特征与多分类及 linear_tree 显式拒绝、CatBoost `scale_and_bias`、CatBoost 非 oblivious 显式拒绝、单叶 `soa` 常量返回、空批量向量重载保护、H13 `branch_free`/`if_else` 分组 O3 与生成期常数折叠。H14（`soa` 64 位打包）因 `.rodata` 代价暂不启用；H1/H2/H3 低优先暂不启用。
- 本地回归：`pytest tests -q` 143 passed, 4 skipped；`ruff check`、`ruff format --check`、`mypy`、`scripts/check_release_consistency.py` 均通过；新增 `tests/test_qa_030_regressions.py` 覆盖多 `.so` 双向加载与 `nm -D` 无 `u` 符号、三框架 NaN 与 auto 回退、scale/bias、显式拒绝、单叶 `soa`、`-O0`/`-O2` 空批量、H13 数值回归。
- QA 128 例套件 3 次重复（通过 `check_treemodel2cpp_api.suite.run_once` 在项目 `.var/qa_full3` 独立执行）：3 次结果一致，每次 128 例中 110 PASS、11 REJECT_PASS、7 ERROR。7 ERROR 均为显式可读 `ValueError` fail-closed（`edge_lgb_categorical`、`edge_cat_categorical`、`edge_cat_lossguide`、`edge_cat_depthwise`、`edge_lgb_multiclass`、`edge_cat_multiclass`、`edge_lgb_linear_tree`），符合 issue「不支持能力显式可读异常」预期；QA `suite_edge.py` 将转换阶段异常计入 ERROR 而非 PASS/REJECT_PASS。
- 其余 8 条原失败/报错用例已 PASS：`edge_lgb_missing_nan`、`edge_xgb_missing_nan`、`edge_cat_missing_nan`、`edge_cat_scale_bias`、`edge_lgb_const_soa`、`edge_hdr_empty_batch_O0`、`multi_load_a_then_b_second`、`multi_load_b_then_a_second`。

## 2026-12-31 0.3.2 H13 条件化优化级别修复记录

- 版本：`treemodel2cpp 0.3.2`（`pyproject.toml` 与 `__version__` 已同步）。
- 问题：QA issue `20261231-085933-a5c43d4c`（signature `treemodel2cpp-0.3.1-h13-regression-xgboost35-20261231`）：0.3.1 将 `branch_free`/`if_else` 遍历函数无条件改为 `optimize("O3")`，在 xgboost 3.5.0 500 树 depth-6（无单叶常数树）模型上单样本 p50 回退约 17%、objdump 指令数 +54.5%。
- 修复：`treemodel2cpp/generators/cpp_generator.py` 新增 `_select_opt_level`，确定性判据为「至少一个多树分组包含单叶常数树（常数折叠实际生效）」才输出 `optimize("O3")`，否则保持 `optimize("Os")`；常数折叠逻辑保持不变。`tests/test_qa_030_regressions.py` 新增无单叶常数树保持 `Os` 的回归用例。
- 验证：目标 `.venv`（Python 3.12.9、xgboost 3.5.0）下独立复现并与 0.3.0 基线头文件对比，数值 `max_abs_diff=0.0`、`max_abs_err=5.72e-05`、`n_gt_1e4=0`，O3 计数恢复为与 0.3.0 基线一致的 2（LUT），遍历分组恢复 `Os`，单样本与批量延迟回到基线水平。
