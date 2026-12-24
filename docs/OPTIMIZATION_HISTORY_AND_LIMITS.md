# 优化过程、局限性与其他机器复现指南

本文档记录 treemodel2cpp 推理性能优化的完整过程、已实测结论、失败方案与已知边界，并提供其他机器复现、对比和合并结果的统一流程。历史文档（`ADVANCED_METHODS.md`、`METHOD_BEST_SCENARIOS.md`、`treemodel2cpp_benchmark_summary.md`）中的旧数值来自不同模型/硬件/编译口径，不能与本文表格直接比较。

## 统一基准口径

以下口径是本文所有表格与 `tools/benchmark_variants.py` 的默认口径：

- 模型：sklearn `load_breast_cancer`（30 特征，`train_test_split(test_size=100, random_state=42, stratify=y)`，469/100 划分），100 个测试样本
  - 主模型：CatBoost `iterations=500, depth=6, learning_rate=0.1, random_seed=42`
  - 对照：XGBoost `num_boost_round=500, max_depth=6, eta=0.1, seed=42`（实际树深 5）
  - 对照：LightGBM `num_boost_round=500, num_leaves=31/63/127, learning_rate=0.1, seed=42, num_threads=1`
- 编译：`g++ -std=c++17 -O3 -march=native -mavx2 -fno-omit-frame-pointer`（生产 `build_so` 的候选 flag 可能不同，对比时必须使用同一组 flag）
- 计时：`taskset -c 0`，C++ `clock_gettime(CLOCK_MONOTONIC)` 逐样本计时，每轮 100 样本，预热 200 轮全量，3 次独立重复，每次 2000 轮 × 100 样本
- 指标：单样本耗时 / 树数得到 ns/tree；报告 p50、p99、max 的 3 次重复中位数；不扣循环基线
- 正确性：与 Python 框架 raw score 对比 max_abs_err（float32 输出允许 < 1e-4），并检查 objdump 指令计数（`vgather*`、`vblendvps`）与 `.rodata` 字节数
- 机器信息必须随结果记录：CPU 型号、SMT 状态、scaling_governor、perf_event_paranoid、g++ 版本、CPU 绑核与兄弟核负载

## 优化演进过程

### 阶段 0：既有基线

- `branch_free`：无分支遍历 + 合并树函数，通用概率最高。
- `soa`：按深度组织、AVX2 8 树并行，要求 `depth<=12`、填充率 `>=0.5`、预估只读字节在预算内。
- `oblivious_scalar` / `oblivious_simd`：把树转成对称树 LUT 查表；CatBoost 原生对称树全森林同 k，XGBoost 树 k 值混合（1..12）。
- `oblivious_hybrid`：按 k 分组 LUT（AVX2） + 其余树遍历，避免统一补齐到最大 k。

早期发现的问题：`auto` 静态选型在 XGBoost 上选 `oblivious_simd`，但该生成器会把全部树补齐到 `max_k`，实际 LUT 为 `n_trees * 2^max_k * 4`（500 树、k=12 时为 8,192,000 B），远超 256 KiB 预算。该问题在阶段 2 修复。

### 阶段 1：特征供给与层去重（E1/E2）

1. **E1 预广播 + `vblendvps`**：把特征向量按 8 lane 预广播，用编译期静态掩码 `_mm256_blendv_ps` 选择每 lane 的特征，替代 `vgather`/标量 `_mm256_setr_ps`。
   - CatBoost 500 树：p50 从 3.166 降至 1.622（regroup 后 1.202），p99 从 17.474 降至 10.780（regroup 后 6.572），`.rodata` 从 151,872 降至 141,920（regroup 后 138,656），误差 2.786e-06~3.992e-06。
   - 前置统计 d 直方图（CatBoost 每层 8 树 distinct 特征数）：current `{1:27, 2:54, 3:73, 4:58, 5:48, 6:44, 7:38, 8:30}`（372 层，1224 次 blend 操作）；regroup `{1:131, 2:80, 3:74, 4:43, 5:36, 6:7, 7:1}`（542 次）。
2. **E2 层条件去重**：相同层内跨树重复的 `(feature, threshold)` 条件合并为共享条件表，用 `cid` 索引。
   - 前置统计 c 直方图（CatBoost 跨 8 树 distinct 条件数）：`{1:23, 2:45, 3:61, 4:59, 5:43, 6:31, 7:26, 8:84}`。
   - `e2_layer_dedup` p50 2.966 / p99 15.008 / rodata 150,016 / err 2.786e-06。

### 阶段 2：去重 + 特征供给纳入生成器与 auto（E3）

实现 `soa_dedup`（float32/AVX2，`max_depth<=12`）：某层所有树 d_i=1 时按 8 树 SIMD 广播比较，否则每棵树-层去重条件表 + `cid` 索引；`soa_dedup_blend` 在上述基础上对广播层使用预广播 + 静态 blend 掩码。`oblivious_simd_generator` / `oblivious_hybrid_generator` 增加 `feature_mode="gather"|"blend"`，新增 `oblivious_hybrid_blend`。

去重判据：`d1_share >= 0.5 or (fill_rate >= 0.5 and symmetry_score >= 0.8)`，同时要求 `max_depth<=12`、float32、AVX2、预估 dedup 字节 ≤ 内存预算（默认 256 KiB）。统计口径与生成器一致（含缺失子节点的默认条件填充）。

三类模型统计与五配置结果（p50/p99/max ns/tree，rodata B，max_abs_err）：

| 模型 | 统计 | soa | soa_dedup | soa_dedup_blend | oblivious_simd | oblivious_simd_blend* |
|------|------|-----|-----------|-----------------|----------------|------------------------|
| CatBoost | fill=1.0 d1=1.0 sym=1.0 eligible | 5.130/30.178/1051.8, 285,760, 9.95e-06 | 2.524/12.404/473.5, 143,308, 9.95e-06 | 2.624/19.896/812.6, 141,968, 9.95e-06 | 3.186/22.882/525.2, 151,872, 2.79e-06 | 1.624/20.840/1106.1, 141,920, 2.79e-06 |
| XGBoost | fill=0.0926 d1=0.635 sym=0.795 eligible | 6.012/37.450/427.9, 141,760, 9.54e-07 | 8.014/49.112/609.1, 101,872, 9.54e-07 | 5.270/33.042/867.9, 102,192, 9.54e-07 | 9.036/31.760/1608.6, 8,239,632, 1.14e-05 | 1.062/2.084/351.1, 126,288, 1.14e-05 |
| LightGBM 31 | fill=0.00028 d1=0.242 sym=0.517 不满足 | unavailable (depth 15>12) | 26.847/91.201/1583.9, 2,484,116, 2.07e-05 (compact) | unavailable (compact 无 SIMD supply) | unavailable (max k=30>20) | 3.531/29.506/1187.3, 85,440, 1.99e-06 (per-k+remainder) |
| LightGBM 63 | 不满足 | unavailable | 19.648/69.307/1801.0, 2,499,572, 1.93e-05 | unavailable | unavailable | 2.865/19.510/911.9, 85,472, 1.83e-06 |
| LightGBM 127 | 不满足 | unavailable | 18.961/62.037/1944.0, 2,499,572, 1.93e-05 | unavailable | unavailable | 3.005/23.499/1246.3, 85,472, 1.83e-06 |

\* 对 XGBoost 是混合 k 的 per-k/remainder blend 方案，对应生产方法 `oblivious_hybrid_blend`；LightGBM 同理为 per-k LUT blend + traversal remainder。

判定：没有一套组合能在三类模型上都稳健且不劣于 3.15 ns/tree。因此不设全局默认，只把 `soa_dedup`/`soa_dedup_blend`/`oblivious_hybrid_blend` 纳入构建期 benchmark 候选与显式 `method`；最终方法由目标机器上的构建期微基准从可行候选中实测选出（`auto_bench.py`）。CatBoost 上 `oblivious_simd_blend`/`soa_dedup` 最快，XGBoost 实测仍 `branch_free` 最优，LightGBM 仍 `oblivious_hybrid` 最优。

### 阶段 3：XGBoost 自动选型预算修复（E4）

- 同模型同口径重测 XGBoost：

| 方法 | p50 | p99 | max | `.rodata` (B) | max_abs_err | objdump |
|------|-----|-----|-----|---------------|-------------|---------|
| oblivious_simd | 7.814 | 40.256 | 1280.902 | 8,239,632 | 1.144e-05 | vgather=12 |
| oblivious_hybrid | 1.282 | 12.384 | 993.484 | 128,168 | 1.144e-05 | vgather=50 |
| oblivious_scalar | 10.020 | 46.326 | 2259.340 | 8,240,004 | 9.537e-07 | vgather=0 |
| soa | 4.108 | 16.690 | 1058.986 | 141,760 | 9.537e-07 | vgather=1 |
| soa_dedup | 5.430 | 27.030 | 1909.542 | 101,872 | 9.537e-07 | vgather=1 |

- 修复：`AutoPlan.padded_simd_lut_bytes = n_trees * 2^max_k * 4`；`lut_tree_indices` 覆盖全部树且 k 混合时静态选 `oblivious_hybrid`（按 k 分组不补齐）；`oblivious_simd` 仅在所有树同 k 或 padded 字节 ≤ 预算时进入 benchmark 候选；`soa_dedup` 增加 `estimated_dedup_bytes` 预算门禁。修复后 XGBoost padded=8,192,000 B、LUT=121,648 B、dedup 预估=91,332 B，候选不含 `oblivious_simd`，auto 实测选 `branch_free`。

### 阶段 4：尾延迟来源（E5）

逐样本记录每次 pass 的 max 出现位置，并重测四种环境（CatBoost 500 树）：

| 环境 | p50 | p99 | max | pass_max 均值 | 兄弟核 busy fraction |
|------|-----|-----|-----|---------------|----------------------|
| a: cpu0，SMT 开，schedutil，预热 200 | 3.166 | 16.932 | 877.566 | 10,153.4 | 0.111 |
| b: 空闲兄弟核物理核（cpu39/sibling103） | 3.166 | 3.786 | 77.546 | 2,785.6 | 0.122（探针时 0.0/0.0） |
| c: performance 调频 | BLOCKED（scaling_governor 不可写，当前 schedutil） | — | — | — | — |
| d: cpu0，预热 2000 | 3.186 | 20.378 | 765.294 | 11,343.3 | 0.347 |
| d: 空闲兄弟核，预热 2000 | 3.146 | 4.488 | 76.924 | 2,901.0 | 0.043 |

max 位置分布分散（单个样本成为每轮最大值的占比 0.48%~1.62%，首样本成为每轮最大值的轮次占比 1.05%~1.52%），不是固定样本或首调用伪影。b 使 max 下降约 11 倍、p99 下降约 4.5 倍，而预热 200→2000 几乎无改善，判定尾延迟主因为 SMT 兄弟核干扰，非算法/访存缺陷或预热不足。`/sys/devices/system/cpu/smt/control` 也不可写。

### 阶段 5：双精度累加折中（E6，负结果）

`partial4`（4 个 float32 部分和 + 末尾转 double 合并）对照：

| 变体 | p50 | p99 | max | rodata | max_abs_err | objdump |
|------|-----|-----|-----|--------|-------------|---------|
| float32（生产 oblivious_simd） | 3.146 | 4.788 | 255.098 | 151,872 | 2.786e-06 | baseline |
| double（生产 accum_double） | 3.466 | 5.128 | 637.434 | 151,872 | 8.444e-08 | accum_double |
| partial4 | 3.206 | 21.360 | 1266.356 | 151,872 | 1.943e-06 | vgather=6, vmovss=17 |

partial4 误差 1.943e-06 未接近 8.444e-08，p50 也未达到 ≤3.15 的判据，且 p99/max 退化。结论：不接入 partial4，保持 `accum_double` 为显式可选参数。

## 当前 auto 选型逻辑

1. 静态护栏计算 LUT k 直方图、累积字节、`padded_simd_lut_bytes`、SoA 填充率与深度、层去重统计（`d1_share`/`symmetry_score`/`estimated_dedup_bytes`）。
2. 可行候选：`branch_free` 恒有；LUT 条件满足时加入 `oblivious_simd/scalar`（同 k 或 padded 字节在预算内）或 `oblivious_hybrid`（混合 k 不补齐），AVX2 时加 `oblivious_hybrid_blend`；SoA 护栏满足时加 `soa`；去重判据、深度、float32、AVX2、dedup 预算满足时加 `soa_dedup`/`soa_dedup_blend`。
3. 默认 `measure=True` 时在目标机器上编译并计时每个候选，取最快方法；因此不同 CPU 上最终选型自动适配，不需要手工硬编码机器规则。

## 局限性与已知边界

1. **硬件与并发干扰**：上述绝对延迟只在所列 CPU/绑核/兄弟核负载下成立。SMT 兄弟核繁忙会让 max 尾延迟放大一个数量级；性能对比必须固定 CPU、记录 governor 与兄弟核 busy fraction。
2. **权限限制**：当前环境 `perf_event_paranoid=4`，无法采集硬件缓存计数器，只有计时、工作集字节与 objdump 证据，不能声称 L1/L2 miss 结论；无法写 `scaling_governor`、`smt/control`，阶段 4 的 (c) performance 调频与真正关闭 SMT 为 BLOCKED，解锁判据分别是"获得 root/运维写入权限或调频权限"与"运维关闭 SMT"。
3. **AVX-512**：本机 Zen3 无 AVX-512，批量 16 通道 AVX-512 方案 BLOCKED；解锁判据是获得支持 AVX-512 的目标硬件，动作是在该硬件另行编译和实验。
4. **方法适用边界**：
   - `soa` / `soa_dedup` / `soa_dedup_blend` 仅 float32 + AVX2，且 `depth<=12`；LightGBM 非对称深树（depth 15）不满足 SoA 与去重条件。
   - LightGBM compact 去重路径是标量 per-tree，无 SIMD feature supply，故 `soa_dedup_blend` 不可用。
   - `oblivious_simd` 会把混合 k 森林补齐到 `2^max_k`，只能用同 k 或 padded 预算内；混合 k 森林应使用 `oblivious_hybrid`/`oblivious_hybrid_blend`。
   - `soa_dedup` 的叶表按最大深度补齐，深度大或树多时内存上升；已用 `estimated_dedup_bytes` 做预算门禁，但估算与实际编译产物可能有<5% 偏差，最终以 `.rodata` 实测为准。
5. **性能与精度 tradeoff**：float32 误差典型 2.8e-06~1.1e-05；需要严格双精度时用 `accum_double`（p50 约慢 10%，误差可到 8.4e-08）。partial4 方案已证伪。
6. **旧文档数值**：`ADVANCED_METHODS.md`、`METHOD_BEST_SCENARIOS.md`、`treemodel2cpp_benchmark_summary.md` 中的旧延迟来自早期硬件/模型/编译口径，不能与新表混排。

## 其他机器复现与结果合并

1. 安装依赖并准备环境：Python 3.10+、`g++`（启用 AVX2）、`numpy`、`scikit-learn`、`catboost`、`lightgbm`、`xgboost`。
2. 在仓库根目录执行：

```bash
python3 tools/benchmark_variants.py --output .var/bench/results-$(hostname).json
```

脚本使用与本文相同的模型种子、编译 flags、预热/重复/计时口径，输出每个模型 × 方法的 p50/p99/max、`.rodata`、`max_abs_err`、objdump 指令计数与环境信息（CPU、governor、SMT、perf paranoid、g++ 版本）。脚本默认所有产物落在 `.var/bench/`，不写系统临时目录。

3. 对比必须保证：同一模型种子与划分、同一编译 flags、同一绑核/预热/重复设置；只比较同表同行的机器结果，不跨口径比较。
4. 合并建议：对每台机器分别记录结果，按 CPU 型号分组取方法间排序；若新机器上某候选在 CatBoost/XGBoost/LightGBM 三类模型都稳定优于当前候选，并给出 ≥3 次重复的统计结果，再调整 `auto_plan.py` 判据或候选集合，并在本文档表格新增一行（附机器环境）。不要在未复测前把单机结论写成全局默认。
5. `auto` 本身在构建期对目标机器实测可行候选，因此普通用户无需手工合并结果：直接在目标机器使用默认 `auto` 即可获得该机器最优可行方法；`benchmark_variants.py` 的结果用于审计、对比和推动新候选/判据。

## BLOCKED 清单与解锁判据

| 项目 | 阻塞原因 | 解锁判据 | 解锁后动作 |
|------|----------|----------|------------|
| AVX-512 批量方案 | 当前 Zen3 无 AVX-512 | 取得支持 AVX-512 的硬件（AWS 候选：Intel Ice Lake c6i/m6i/r6i、Sapphire Rapids c7i/m7i/r7i、AMD Genoa Zen4 c7a/m7a/r7a；Zen3 c6a/m6a/r6a 不支持） | 在目标硬件编译 16 通道版本并复测误差/延迟/rodata |
| perf 硬件计数器 | `perf_event_paranoid=4` | 放宽参数或授予计数器权限 | 采集 cache miss/branch 计数并与工作集推断交叉验证 |
| 阶段 4 (c) performance 调频 | `scaling_governor` 不可写（schedutil） | root/运维写入或授权 | 重跑 E5 四环境确认 governor 影响 |
| 阶段 4 (b) 关闭 SMT | `smt/control` 不可写 | root/运维关闭 SMT | 在物理核独占用条件下重测并对齐 busy fraction 口径 |
