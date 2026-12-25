# 优化过程、局限性与其他机器复现指南

本文档记录 treemodel2cpp 推理性能优化的完整过程、已实测结论、失败方案与已知边界，并提供其他机器复现、对比和合并结果的统一流程。历史文档（`ADVANCED_METHODS.md`、`METHOD_BEST_SCENARIOS.md`、`treemodel2cpp_benchmark_summary.md`）中的旧数值来自不同模型/硬件/编译口径，不能与本文表格直接比较。

## 统一基准口径

以下口径是本文所有表格与 `tools/benchmark_variants.py` 的默认口径：

- 模型：sklearn `load_breast_cancer`（30 特征，`train_test_split(test_size=100, random_state=42, stratify=y)`，469/100 划分），100 个测试样本
  - 主模型：CatBoost `iterations=500, depth=6, learning_rate=0.1, random_seed=42`（500 棵深度 6）
  - 对照：XGBoost `num_boost_round=500, max_depth=6, eta=0.1, seed=42, min_child_weight=0, lambda=0, nthread=1`（500 棵全部深度 6；旧脚本使用默认 `min_child_weight=1`，在 469 样本上后期 Hessian 衰减退化为 370 棵深度 1 树桩、最大深度仅 5，平均叶数 2.964）
  - 对照：LightGBM `num_boost_round=500, max_depth=6, num_leaves=64, learning_rate=0.1, seed=42, num_threads=1, min_child_samples=20, min_sum_hessian_in_leaf=0, min_split_gain=0`（499 棵深度 6 + 1 棵深度 5；旧配置 `num_leaves=31/63/127` 未设 `max_depth`，实际最大深度 15）
  - 历史名称 `lightgbm_31/63/127` 保留旧参数（未设 `max_depth`、默认 Hessian 下限），仅用于复现旧表；新基准默认模型为 `catboost,xgboost,lightgbm_d6`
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

> 本阶段表中 XGBoost 行使用旧默认 `min_child_weight=1`（实际浅树，最大深度 5），LightGBM 31/63/127 行使用未设 `max_depth` 的旧配置（实际最大深度 15，437 棵树）；这两类历史结果不代表 500 树深度 6 模型，已由阶段 7“深度 6 同口径重测”取代。

判定：没有一套组合能在三类模型上都稳健且不劣于 3.15 ns/tree。因此不设全局默认，只把 `soa_dedup`/`soa_dedup_blend`/`oblivious_hybrid_blend` 纳入构建期 benchmark 候选与显式 `method`；最终方法由目标机器上的构建期微基准从可行候选中实测选出（`auto_bench.py`）。旧模型配置口径下：CatBoost 上 `oblivious_simd_blend`/`soa_dedup` 最快，XGBoost 实测仍 `branch_free` 最优，LightGBM 仍 `oblivious_hybrid` 最优；深度 6 重测结论见阶段 7。

### 阶段 3：XGBoost 自动选型预算修复（E4）

- 同模型同口径重测 XGBoost：

| 方法 | p50 | p99 | max | `.rodata` (B) | max_abs_err | objdump |
|------|-----|-----|-----|---------------|-------------|---------|
| oblivious_simd | 7.814 | 40.256 | 1280.902 | 8,239,632 | 1.144e-05 | vgather=12 |
| oblivious_hybrid | 1.282 | 12.384 | 993.484 | 128,168 | 1.144e-05 | vgather=50 |
| oblivious_scalar | 10.020 | 46.326 | 2259.340 | 8,240,004 | 9.537e-07 | vgather=0 |
| soa | 4.108 | 16.690 | 1058.986 | 141,760 | 9.537e-07 | vgather=1 |
| soa_dedup | 5.430 | 27.030 | 1909.542 | 101,872 | 9.537e-07 | vgather=1 |

- 修复：`AutoPlan.padded_simd_lut_bytes = n_trees * 2^max_k * 4`；`lut_tree_indices` 覆盖全部树且 k 混合时静态选 `oblivious_hybrid`（按 k 分组不补齐）；`oblivious_simd` 仅在所有树同 k 或 padded 字节 ≤ 预算时进入 benchmark 候选；`soa_dedup` 增加 `estimated_dedup_bytes` 预算门禁。修复后旧浅树 XGBoost padded=8,192,000 B、LUT=121,648 B、dedup 预估=91,332 B，候选不含 `oblivious_simd`，auto 实测选 `branch_free`（深度 6 配置下 SoA 实测快于 `branch_free`，见阶段 7）。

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

### 阶段 5B：单样本单点实验（S2/S4/S5/S7/S9/P6）

以下实验在统一口径（CatBoost 500 树 depth=6）下进行，未纳入默认 API 的结论保留为负结果：

- **P6 依赖链诊断**：特征值换常数 p50/p99 0.70/0.96 ns/tree，阈值换常数 3.11/4.87，组间交织 2 组 2.94、4 组 2.75，按深度遍历 3.73（慢于按 8 树组 3.17），支持延迟主要受每层依赖链约束；perf 硬件计数器因 `perf_event_paranoid=4` 不可用（BLOCKED）。
- **S2 特征供给替换**：objdump 确认 CatBoost gather 版 6 处 `vgatherdps`，标量 load+insert 与索引外提 0 处。CatBoost p50/p99：gather 3.166/4.848、标量 3.806/4.088、外提 3.788/4.068，误差均 2.786e-06；LightGBM 31/63/127：gather 2.453/4.860、2.499/4.883、3.529/5.043，标量 2.362/4.197、2.339/4.217、2.453/4.929。CatBoost gather p50 更低但 p99 更高，LightGBM 标量 p50/p99 更低；现有 `oblivious_simd` 只有单一 gather 实现，不替换，记为按模型选型候选。
- **S4 有效 k（逐位独立性）**：CatBoost 删除前 k=6 共 500 棵，删除后可降位仅 2 棵（0.0040），LUT 128,000→127,496 B，延迟 3.45/4.81 ns/tree，与删除前逐样本最大绝对差 1.78e-15；LightGBM 310 棵 eligible 树可降位 2 棵（0.00645），LUT 66,576→62,224 B。均低于 30% 门限，记「本模型无冗余位」，不纳入生成器。
- **S5 uint16 LUT 量化（淘汰）**：LUT 128,000→64,000 B，scale=1.4727e-5；p50/p99 3.606/4.93~5.11，float64 对照 3.466/4.85~5.09；uint16 max_abs_err=2.504e-4 超过 2e-5 门限（23 个样本超限），判定淘汰；后续 E9 int16 叶值同样未过门限。
- **S6 双精度累加（保留可选参数）**：四种方法 double 累加误差均 8.444e-8（float32 为 9.949e-6/2.548e-6/9.949e-6/2.786e-6，剩余误差来自叶值 float32 存储）；延迟基本不变或略升（soa 5.030→5.030、branch_free 8.536→9.00、oblivious_scalar 3.146→3.21、oblivious_simd 3.146→3.47 ns/tree），默认保持 float32，新增 `gen_header`/`build_so` 可选参数 `accum_double`（`cstyle=True` 不支持）。
- **S7 多线程森林切分（不设为默认）**：500/1000/5000 树 × N=1/2/4 × 绑核/不绑核 × 3 次，全部方案与单线程最大绝对差=0。p99 改善 ≥1.5 倍仅 1000 树不绑核 N=2（9.057→5.841，1.55 倍）与 5000 树不绑核 N=4（7.694→4.198，1.83 倍）；绑核组 p99 全部恶化（500 树 N=1 5.03→N=2 18.052→N=4 21.14，5000 树 N=1 7.416→N=2 25.137→N=4 19.442），max 抖动达数微秒；不设为默认、不新增多线程 API。
- **S9 按层去重（初版）**：CatBoost 每层 d_i 均为 d=1，dedup p50/p99 2.524/3.788、rodata 143,308 B、err 9.949e-6，快于 oblivious_simd 3.146/4.788 与 soa 285,760 B；compact 5.09/11.18、160,528 B。旧配置 LightGBM（未设 max_depth，实际全局深度 15>12）不可生成，hybrid 基线 2.522/2.453/3.622，dedup_compact 18.62/18.32/18.52、~2.48~2.50 MB 更慢；设 `max_depth=6` 后 SoA 可生成且实测最快（见阶段 7 深度 6 重测）。XGBoost 旧浅树 soa 4.168/141,760 B、dedup 5.43、compact 3.648、hybrid 1.282 最快。后续阶段 1~2 将去重与 blend 纳入生成器与 benchmark 候选。

### 阶段 5C：批量、构建期微基准、LUT 压缩与近似路线（E4/P7、E7、E8、E9）

- **E4/P7 跨样本批量（1000 树、100 特征、500 样本）**：
  - depth=6 单样本 p50/p99：soa 5400/12763、跨样本 AVX2 8 通道（xs）5520/11832 ns/sample；批量 1/16/100/500 的 ns/sample：soa 5216.5/5358.7/5149.3/5216.3，xs 4436.1/966.1/1127.7/993.2。
  - depth=10 单样本 p50/p99：soa 13054/30667、xs 7794/17423；批量 soa 14538.4/13027.7/13282.9/13320.3，xs 8788.8/2304.5/2664.6/2443.7；max_abs_diff=0；rodata d6 571,172/304,032 B、d10 9,211,172/4,176,032 B。
  - 批量 ≥16 时 xs 吞吐快约 4.6~5.7 倍（depth 6 4.6~5.4、depth 10 5.0~5.7）；单样本延迟与 SoA 接近或更低。16 通道 AVX-512 当时因本机 Zen3 无 AVX-512 记 BLOCKED（阶段 6 已解锁硬件）。
- **E7 构建期微基准替代静态 auto**：96 配置网格静态 auto regret（选中耗时/最优耗时）min 1.0 / p50 1.645 / p95 2.758 / max 3.253，49/96 超 1.5；最坏 T=100 D=4 nl=31 F=200（auto=soa 2621.6 vs branch_free 805.9）。接入 `auto_bench.py` 后真实模型：LightGBM_31/63/127=oblivious_hybrid，regret 1.0/1.0/1.006；CatBoost=oblivious_simd，1.0；XGBoost 由静态 oblivious_simd 7.976 改 branch_free（regret 9.043→1.0）。合成 16 配置子集在方案二代理引擎 max regret 2.818，因 auto_bench 测生产生成器而网格用简化代理引擎，口径不同，不作为生产失败。新增 `oblivious_hybrid` 候选与测试。
- **E8 LUT 压缩与部分对称化**：
  - CatBoost（k_hist `{6:500}`、entries 32,000、不同叶值 8,926）：dense p50/p99 4.028/11.380、err 2.786e-6、rodata 150,016 B；packed 4.568/11.702、90,592 B；twolevel 3.828/8.878、149,824 B；partial_j2/3/4 12.884/10.400/7.292、err 9.949e-6、rodata 267,584/271,552/275,552 B。
  - LightGBM_31（437 树、k 1~30、LUT 310 树）：dense 1.648/2.003/1.263e-6/69,576 B、packed 1.777/2.326/22,536 B、twolevel 2.068/2.458/27,688 B；LightGBM_63 真实重塑（min_child_samples=5、373 树、k 1~62、LUT 267 树、entries 13,474、不同叶值 702）：dense 1.086/1.727/1.302e-6/56,384 B、packed 1.161/1.876/18,432 B、twolevel 2.176/2.551/21,024 B；LightGBM partial 无 top-j uniform 树 unavailable。
  - 关键结论：非对称树全路径展开后 2^k 个 mask 都是键，CHD/PTHash 无法降到 O(L)，只能值去重或两级块去重；仅 CatBoost 可顶部对称化；分界为 k≤12 用稠密表、k>12 用 packed；当前实现未把 packed/twolevel 纳入默认生成器。
- **E9 近似路线（全部淘汰）**：无损基线 max_err=0、corr=1、AUC=0.994852、Acc=0.95。int16_leaf max_err=2.344e-4 FAIL；depth_trunc_5/4/3 max_err=0.763/1.704/2.552、corr 0.998971/0.996980/0.994802 FAIL；tail_trunc_25/50/100 max_err=8.163e-3/1.840e-2/3.147e-2、corr 0.99999999/0.99999955/0.99999949 FAIL；组合变体同样失败。全部未同时满足 `corr>=0.9999` 且 `max_abs_err<=1e-6`，不纳入生成器。

### 阶段 6：AWS Ice Lake（AVX-512）目标机验证

- 目标机：Intel Xeon Platinum 8375C @ 2.90 GHz（Ice Lake，2 vCPU 为同一物理核的两个 SMT 线程），CPU flags 含 `avx512f/avx512dq/avx512bw/avx512vl/avx512vbmi/avx512_vnni/avx512_bitalg/avx512_vpopcntdq/avx512_ifma`；Ubuntu glibc 2.43，`smt/active=1`，`perf_event_paranoid=4`，无 cpufreq 目录（无 scaling_governor）。
- 远程无 g++ 与 Python 科学栈，产物在本地 Ubuntu 24.04（g++ 13.3.0、glibc 2.39）编译后上传；`taskset -c 0`、预热 200 轮、2000 轮×100 样本、3 次独立重复取中位数，口径与阶段 1~5 一致。
- 探测程序实际执行 zmm 16 通道 FMA、AVX2 FMA 对照与 AVX-512 gather：`AVX512_PROBE avx512_fma_max_err=0 avx2_fma_max_err=0 gather_max_err=0 zmm0=1`，确认 AVX-512 指令可运行。
- 编译目标对照：ICE 目标 `-O3 -std=c++17 -march=icelake-server -mavx512f -mavx512bw -mavx512vl -mavx512dq -fno-omit-frame-pointer`；AVX2 对照 `-march=haswell -mavx2`。
- root 权限与目标机原生编译：目标机 `ubuntu` 可用 `sudo -n` 切 root。root 安装 `g++ 15.2.0`（apt），在目标机用 `-O3 -std=c++17 -march=native -fno-omit-frame-pointer` 原生编译 22 个变体、2 个 harness 与 probe，22/22 成功；原生 probe objdump 有 11 行 zmm/掩码指令并输出误差 0。root 可写 `/sys/devices/system/cpu/smt/control`：关闭后 `smt/active=0`、`nproc=1`，测试后恢复 `active=1`、`nproc=2`。root 可将 `perf_event_paranoid` 改为 `-1`，但 Nitro 实例 `/sys/bus/event_source/devices` 只有 `breakpoint/kprobe/msr/power/software/tracepoint/uprobe`，无 CPU PMU，`perf stat -e cycles,instructions,cache-misses` 仍报 `No supported events found`（硬件计数器不可用）。

| 模型 | 方法 | ICE 编译 p50/p99/max | AVX2 编译 p50 | 本机 Zen3 p50 | .rodata (B) | max_abs_err | n_gt_1e4 |
|------|------|----------------------|---------------|----------------|-------------|-------------|----------|
| CatBoost | cb_base_branch_free | 6.524/13.890/144.842 | 6.510 | 8.536 | 36508 | 2.55e-06 | 0 |
| CatBoost | cb_base_oblivious_hybrid | 2.146/2.188/92.036 | 1.930 | 3.166 | 151896 | 2.79e-06 | 0 |
| CatBoost | cb_base_oblivious_scalar | 3.198/3.216/90.120 | 3.198 | 3.146 | 152000 | 9.95e-06 | 0 |
| CatBoost | cb_base_oblivious_simd | 2.140/2.168/44.274 | 1.928 | 3.146 | 151896 | 2.79e-06 | 0 |
| CatBoost | cb_base_soa | 6.586/6.844/136.554 | 6.724 | 5.030 | 285760 | 9.95e-06 | 0 |
| CatBoost | cb_e1_blend | 1.808/1.838/56.510 | 1.986 | 1.622 | 141944 | 2.79e-06 | 0 |
| CatBoost | cb_e1_blend_regroup | 1.284/1.332/56.872 | 1.400 | 1.202 | 138680 | 3.99e-06 | 0 |
| CatBoost | cb_e1_gather | 2.142/2.172/131.926 | 1.932 | 3.166 | 151896 | 2.79e-06 | 0 |
| CatBoost | cb_e1_scalar | 2.614/2.644/63.158 | 2.632 | 3.806 | 151896 | 2.79e-06 | 0 |
| CatBoost | cb_e2_layer_dedup | 1.806/1.836/37.398 | 1.826 | 2.966 | 150020 | 2.79e-06 | 0 |
| CatBoost | cb_e3_oblivious_simd | 2.140/2.168/56.100 | 1.928 | 3.186 | 151896 | 2.79e-06 | 0 |
| CatBoost | cb_e3_oblivious_simd_blend | 1.810/1.838/92.740 | 1.982 | 1.624 | 141944 | 2.79e-06 | 0 |
| CatBoost | cb_e3_soa | 6.588/6.912/141.418 | 6.710 | 5.130 | 285760 | 9.95e-06 | 0 |
| CatBoost | cb_e3_soa_dedup | 3.182/3.222/47.566 | 3.186 | 2.524 | 143328 | 9.95e-06 | 0 |
| CatBoost | cb_e3_soa_dedup_blend | 2.544/2.572/46.992 | 2.600 | 2.624 | 141968 | 9.95e-06 | 0 |
| CatBoost | cb_e6_partial4 | 1.806/1.828/94.534 | 1.866 | 3.206 | 151896 | 1.94e-06 | 0 |
| CatBoost | cb_oblivious_simd_dacc | 1.982/2.012/115.054 | - | 3.466 | 151896 | 8.44e-08 | 0 |
| XGBoost | xgb_e4_oblivious_hybrid | 1.038/1.058/34.846 | 1.696 | 1.282 | 128200 | 1.14e-05 | 0 |
| XGBoost | xgb_e4_oblivious_scalar | 10.660/11.140/158.300 | 10.784 | 10.020 | 8240004 | 9.54e-07 | 0 |
| XGBoost | xgb_e4_oblivious_simd | 6.112/6.376/63.162 | 7.324 | 7.814 | 8239680 | 1.14e-05 | 0 |
| XGBoost | xgb_e4_soa | 5.400/5.746/91.946 | 5.486 | 4.108 | 141760 | 9.54e-07 | 0 |
| XGBoost | xgb_e4_soa_dedup | 6.868/7.380/137.924 | 6.840 | 5.430 | 101888 | 9.54e-07 | 0 |

结果判读：

1. 全部 22 个转换产物在目标机运行正确：`n_gt_1e4=0`、`corr=1`，`max_abs_err` 与本机一致（float32 9.54e-07~1.14e-05，double 8.44e-08）；`.rodata` 与阶段 2~5 的差异 ≤48 字节（相对 <0.05%），来自不同编译目标生成的常量/对齐差异，数据表规模一致。
2. 现有生成器使用 AVX2 intrinsics，Ice Lake 编译产物未自动生成 zmm AVX-512 主循环（objdump 仅 `xgb_e4_soa_dedup` 有 2 行 EVEX/掩码指令，其余 0 行 zmm）；16 通道 AVX-512 生成器尚未实现，本阶段只证明目标硬件与编译链路可用。
3. 同机器编译目标对照：ICE 编译并非全面更快。`oblivious_simd` 2.140 vs AVX2 编译 1.928（ICE 慢约 11.0%）；`e1_blend` 1.808 vs 1.986、`e1_blend_regroup` 1.284 vs 1.400、`xgb oblivious_hybrid` 1.038 vs 1.696、`xgb oblivious_simd` 6.112 vs 7.324（ICE 更快）。发布与选型不能仅凭 `-march=native` 假定更快，必须在目标机 benchmark 验证。
4. 目标机单核数值与 Zen3 高负载基线不可直接排名：差异方向不一致（如 CatBoost `oblivious_simd` ICE 2.140 vs 本机 3.146、`branch_free` 6.524 vs 8.536 更快，而 `e1_blend` 1.808 vs 1.622、`soa_dedup` 3.182 vs 2.524 更慢；XGBoost `oblivious_hybrid` 1.038 vs 1.282）。差异混合了 CPU 型号/频率、SMT 单核环境、本机负载与编译器目标，因此只能作目标机口径记录。

目标机原生编译（g++ 15.2.0，`-march=native`）与 SMT 开关对照（p50/p99/max，ns/tree；每配置 3 次独立重复中位数）：

| 模型 | 方法 | 原生 SMT 开 | 原生 SMT 关 | 交叉 ICE SMT 关 |
|------|------|-------------|-------------|-----------------|
| CatBoost | cb_base_branch_free | 6.220/12.616/698.6 | 6.204/12.790/696.7 | 6.508/14.000/184.3 |
| CatBoost | cb_base_oblivious_simd | 2.140/2.170/46.5 | 2.142/2.176/133.3 | 2.140/2.176/132.6 |
| CatBoost | cb_e1_blend | 1.774/1.802/50.0 | 1.820/1.850/122.3 | 1.808/1.842/119.3 |
| CatBoost | cb_e1_blend_regroup | 1.252/1.302/51.3 | 1.294/1.340/133.9 | 1.284/1.332/121.2 |
| CatBoost | cb_e3_oblivious_simd_blend | 1.772/1.800/107.2 | 1.822/1.854/159.0 | 1.808/1.852/114.8 |
| CatBoost | cb_e3_soa_dedup | 3.190/3.236/128.5 | 3.168/3.228/112.6 | 3.174/3.216/126.9 |
| CatBoost | cb_oblivious_simd_dacc | 1.976/2.000/169.8 | 1.978/2.000/204.5 | 1.982/2.010/150.2 |
| XGBoost | xgb_e4_oblivious_hybrid | 1.044/1.064/84.2 | 1.044/1.066/210.4 | 1.040/1.056/117.5 |
| XGBoost | xgb_e4_oblivious_simd | 5.614/6.088/143.8 | 5.618/6.084/202.0 | 6.108/6.332/249.0 |
| XGBoost | xgb_e4_soa | 5.482/5.808/105.5 | 5.478/5.812/151.2 | 5.396/5.738/168.7 |
| XGBoost | xgb_e4_soa_dedup | 6.814/7.546/120.1 | 6.808/7.290/204.7 | 6.878/7.342/320.8 |

5. 目标机原生产物 22/22 编译运行通过：SMT 开、关各 66 次运行（22 变体 ×3 次），全部 `n_gt_1e4=0`、`corr=1`，`max_abs_err` 与交叉编译产物一致（float32 9.54e-07~1.14e-05，double 8.44e-08）；原生 `.rodata` 与交叉 ICE 产物差 ≤136 B（相对 <0.11%），数据表规模一致。
6. 目标机 SMT 开/关对照：p50/p99 变化很小（如 `oblivious_simd` 2.140/2.170 vs 2.142/2.176、`branch_free` 6.220/12.616 vs 6.204/12.790），最大延迟受中断抖动（原生 SMT 开时多数方法 max 40~170 ns/tree，关闭后 112~300 ns/tree；`branch_free` 两者约 697~699）。AWS 空闲单核上未复现本机 Zen3 高负载的 SMT 兄弟核尾延迟放大；E5 的兄弟核归因只适用于本机高负载口径，目标机真正关闭 SMT 的验证已完成。
7. 目标机原生 GCC 15.2.0 与交叉 GCC 13.3.0 ICE 对照：多数方法差异 <1%（`oblivious_simd` 2.140 vs 2.140、`e1_blend` 1.774 vs 1.808、`soa_dedup` 3.190 vs 3.174）；差异较大的是 `branch_free` 6.220 vs 6.508（约 -4.4%）、`xgb oblivious_simd` 5.614 vs 6.112（约 -8.1%）、`xgb oblivious_scalar` 10.142 vs 10.660（约 -4.9%）。交叉编译/原生编译的选择同样需目标机实测，不能假定某个 g++ 版本更快。

复现命令（在项目根目录执行；本机需有 g++ 13+，目标机需支持 AVX-512）：

```bash
g++ -O3 -std=c++17 -march=icelake-server -mavx512f -mavx512bw -mavx512vl -mavx512dq -fno-omit-frame-pointer \
    .var/comment_watchdog/catboost/harness.cpp -ldl -o .var/aws_avx512/bin/cb_harness
g++ -shared -fPIC -O3 -std=c++17 -march=icelake-server -mavx512f -mavx512bw -mavx512vl -mavx512dq -fno-omit-frame-pointer \
    wrapper.cpp -o lib.so
scp cb_harness lib.so ubuntu@<host>:~/treemodel2cpp_aws_test/
ssh ubuntu@<host> "cd ~/treemodel2cpp_aws_test && taskset -c 0 ./cb_harness lib.so 500"

# 目标机原生编译与 root 环境验证（AWS 已验证：g++ 15.2.0；SMT 可关/开；Nitro 无硬件 PMU）
ssh ubuntu@<host> "sudo -n bash -c 'apt-get update && apt-get install -y --no-install-recommends g++'"
g++ -O3 -std=c++17 -march=native -fno-omit-frame-pointer predict.cpp -shared -fPIC -o lib_native.so
sudo -n bash -c 'echo off > /sys/devices/system/cpu/smt/control && cat /sys/devices/system/cpu/smt/active'
sudo -n bash -c 'echo on > /sys/devices/system/cpu/smt/control && cat /sys/devices/system/cpu/smt/active'
sudo -n bash -c 'echo -1 > /proc/sys/kernel/perf_event_paranoid; perf stat -e cycles,instructions,cache-misses true'
```

说明：上述 harness 与模型头文件来自阶段 1~5 的统一基准产物（`.var/comment_watchdog/`，运行时不入库）；其他机器需先用同一模型种子重新生成对应 header 与 harness，再按同样编译/计时口径运行。

### 阶段 7：blend_regroup 生产化与特征亲和度普适性

`e1_blend_regroup` 原先只存在于实验脚本：预广播特征后，同一 SIMD 组（AVX2 8 树 / AVX-512 16 树）在某层出现 `d` 个 distinct 特征就需要 `d-1` 条 blend；树的累加顺序可任意交换，因此在生成前按各层特征亲和度贪心重排同 lane 数个树，使同组尽量共享特征，减少 blend 指令数。阶段 7 将算法提取为生产模块 `treemodel2cpp/core/regroup.py`，并接入 `ObliviousSimdGenerator` / `ObliviousHybridGenerator` 的 `feature_mode="blend_regroup"`，同时新增正式方法与 auto 候选：

- 显式方法：`oblivious_simd_blend_regroup`（`oblivious_simd` + blend + 重分组）与 `oblivious_hybrid_blend_regroup`（`oblivious_hybrid` + blend + 每个 k 组内重分组）。
- auto 候选：LUT 条件满足且 SIMD 目标（AVX2/AVX-512）+ float32 时，`oblivious_simd_blend_regroup`（同 k 或 padded 字节在预算内）与 `oblivious_hybrid_blend_regroup` 进入候选，由目标机构建期微基准与既有候选比较后选择；重分组 group size 随 `lane_count`（8/16）。
- 重排只改变 float32 求和顺序；单元测试覆盖同深度、混合深度、混合 k 与 CatBoost/XGBoost/LightGBM 真实模型，误差仍在 `max_abs_err <= 1e-4` 门限内。
- 混合深度时按 `flatten_oblivious_forest` 的高位补位规则（重复首特征）构造亲和度 key，保证 SIMD 组与实际展平数据一致。

普适性评估脚本 `tools/evaluate_blend_regroup.py` 在统一 breast_cancer 划分上统计每个 8 树组的各层 distinct 特征数（d 均值）与期望 blend 操作数（每组每层 `d-1` 之和；尾部不足 8 树的组不计；LUT cutoff 与生产 hybrid 一致为 k≤12），覆盖 CatBoost depth 4/6/8/10、XGBoost max_depth 4/6/8（`min_child_weight=0, lambda=0` 保持 500 棵树为请求深度）、LightGBM max_depth=6 num_leaves 15/31/63 与合成 CatBoost depth=6、特征池 2~32：

| 配置 | LUT 树 | d 均值(原→重分组) | blend 操作(原→重分组) | 降幅 |
|------|--------|-------------------|-----------------------|------|
| catboost_d4 | 500/500 | 4.19→2.29 | 792→319 | 59.7% |
| catboost_d6 | 500/500 | 4.29→2.46 | 1224→542 | 55.7% |
| catboost_d8 | 500/500 | 4.70→2.65 | 1761→785 | 55.4% |
| catboost_d10 | 500/500 | 4.06→2.26 | 1898→783 | 58.7% |
| xgboost_d4 | 234/500 | 5.55→4.77 | 1028→853 | 17.0% |
| xgboost_d6 | 2/500 | —（无完整 8 树组） | 0→0 | — |
| xgboost_d8 | 87/500 | 1.03→1.03 | 2→2 | 0.0% |
| lightgbm_nl15 | 18/500 | 5.08→4.83 | 49→46 | 6.1% |
| lightgbm_nl31 | 20/500 | 5.08→4.83 | 49→46 | 6.1% |
| lightgbm_nl63 | 20/500 | 5.08→4.83 | 49→46 | 6.1% |
| synthetic_d6_pool2 | 500/500 | 1.99→1.13 | 367→49 | 86.6% |
| synthetic_d6_pool4 | 500/500 | 3.63→2.08 | 980→400 | 59.2% |
| synthetic_d6_pool8 | 500/500 | 5.29→3.06 | 1597→767 | 52.0% |
| synthetic_d6_pool16 | 500/500 | 6.40→4.02 | 2008→1122 | 44.1% |
| synthetic_d6_pool32 | 500/500 | 7.14→4.94 | 2283→1466 | 35.8% |

判读：

1. 算法收益来自树间特征重复，与特征池大小单调相关：合成森林池 2 时 blend 操作减少 86.6%，池 32 时仍减少 35.8%，证明机制不依赖 CatBoost 对称树或 30 特征特例。真实模型上 CatBoost 全 LUT（500/500）减少 55.4%~59.7%；深度 6 的非对称 XGBoost/LightGBM 在 k≤12 LUT 过滤后仅剩 2~234/500（XGBoost，其中 d6 无完整 8 树组）与 18~20/500（LightGBM）棵树，完整 8 树组降幅有限。旧版本该表的 XGBoost/LightGBM 数值来自浅树/depth15 旧配置，已由 `.var/regroup/universality-depth6-results.json` 修正。
2. 收益只作用于 blend 特征供给路径：`d` 由各层 distinct 特征数决定，重分组不改变 LUT 大小，`.rodata` 只减少约数 KB 的代码常量，不降低 LUT 内存占用。
3. 适用边界：需要 SIMD 目标（AVX2/AVX-512）+ float32；直接 `oblivious_simd_blend_regroup` 仍受跳过 padded 预算门禁约束（与 `oblivious_simd` 相同），混合 k 森林走 `oblivious_hybrid_blend_regroup`；标量 LUT、gather 路径与 `soa*` 不受益。非 SIMD 机器仍由 `auto` 选标量或遍历方法。
4. 重排会改变浮点求和顺序，严格确定性逐位一致不保证；已验证 `max_abs_err` 在 2.79e-6~3.99e-6 量级，`n_gt_1e4=0`，需逐位一致的场景应选原顺序方法。

#### 历史配置实测（本地 Zen3 clean，XGBoost 浅树 / LightGBM depth 15）

> 以下表格为修正模型训练参数前的历史结果：XGBoost 使用默认 `min_child_weight=1`（500 棵树中 370 棵为深度 1 树桩，实际最大深度 5），LightGBM 31/63/127 未设 `max_depth`（实际最大深度 15、437 棵树）。这些行不能代表 500 树深度 6 模型，已由下方“深度 6 同口径重测”取代；CatBoost 行不受影响。

本地 AMD EPYC 7543（Zen3，g++ 13.3.0，`-O3 -march=native -mavx2 -fno-omit-frame-pointer`，taskset 绑核，3 次重复中位数）：

| 模型 | 方法 | p50/p99 (ns/tree) | .rodata (B) | max_abs_err |
|------|------|-------------------|-------------|-------------|
| CatBoost 500 | branch_free | 8.356/14.466 | 36508 | 2.55e-06 |
| CatBoost 500 | oblivious_simd | 3.166/3.366 | 151872 | 2.79e-06 |
| CatBoost 500 | oblivious_hybrid_blend | 1.522/1.642 | 141920 | 2.79e-06 |
| CatBoost 500 | soa_dedup_blend | 2.404/2.524 | 141968 | 9.95e-06 |
| CatBoost 500 | oblivious_simd_blend_regroup | 1.122/1.262 | 138656 | 3.99e-06 |
| CatBoost 500 | oblivious_hybrid_blend_regroup | 1.122/1.242 | 138656 | 3.99e-06 |
| XGBoost 500 | branch_free | 0.882/1.002 | 6960 | 1.34e-05 |
| XGBoost 500 | oblivious_hybrid | 1.282/1.462 | 128168 | 1.14e-05 |
| XGBoost 500 | oblivious_hybrid_blend | 1.062/1.422 | 126296 | 1.14e-05 |
| XGBoost 500 | oblivious_hybrid_blend_regroup | 1.282/1.764 | 125680 | 1.24e-05 |
| XGBoost 500 | oblivious_simd_blend_regroup | 4.268/7.134 | 8197960 | 1.24e-05 |
| LightGBM 31 | branch_free | 3.233/4.357 | 20536 | 5.17e-06 |
| LightGBM 31 | oblivious_hybrid | 2.430/3.439 | 86192 | 2.29e-06 |
| LightGBM 31 | oblivious_hybrid_blend | 2.316/3.002 | 85520 | 2.29e-06 |
| LightGBM 31 | oblivious_hybrid_blend_regroup | 2.222/2.913 | 85280 | 2.29e-06 |
| LightGBM 63 | oblivious_hybrid | 2.362/3.002 | 86224 | 2.70e-06 |
| LightGBM 63 | oblivious_hybrid_blend_regroup | 3.439/4.838 | 85312 | 2.70e-06 |
| LightGBM 127 | oblivious_hybrid | 3.622/6.030 | 86224 | 2.70e-06 |
| LightGBM 127 | oblivious_hybrid_blend_regroup | 3.714/5.318 | 85312 | 2.70e-06 |

以上每个方法 9 次独立重复，全部 `n_gt_1e4=0`。

#### 深度 6 同口径重测（500 树 × 3 模型）

统一基准 `tools/benchmark_variants.py --models catboost,xgboost,lightgbm_d6` 已固定并校验三个默认模型的树数与最大深度：`build_models` 为 XGBoost 设置 `min_child_weight=0, lambda=0`，为 LightGBM 设置 `max_depth=6, num_leaves=64, min_child_samples=20, min_sum_hessian_in_leaf=0, min_split_gain=0`，基准启动时解析模型并断言 `(n_trees, max_depth)` 与预期 `(500, 6)` 一致，同时把实际深度直方图、平均叶数与填充率写入结果 JSON，避免再次对浅树误测。

实测环境：AMD EPYC 7543（Zen3，128 线程，无 AVX-512），g++ 13.3.0，`-std=c++17 -O3 -march=native -mavx2 -fno-omit-frame-pointer`，`taskset -c 55`（兄弟核 119，各方法兄弟核 busy fraction 中位数 0~0.011），每方法 3 次独立重复 × 2000 轮 × 100 样本，预热 200 轮，取 p50/p99/max 中位数。模型实测结构：

| 模型 | 树数 | 最大深度 | 深度直方图 | 平均叶数 | 填充率 | max k |
|------|------|----------|------------|----------|--------|-------|
| CatBoost | 500 | 6 | `{6: 500}` | 64.00 | 1.000 | 6 |
| XGBoost | 500 | 6 | `{6: 500}` | 23.27 | 0.364 | 33 |
| LightGBM | 500 | 6 | `{5: 1, 6: 499}` | 17.82 | 0.279 | 23 |

全部方法结果（p50/p99/max ns/tree，`.rodata` B，最大绝对误差；全部 `n_gt_1e4=0`）：

| 模型 | 方法 | p50/p99/max (ns/tree) | .rodata (B) | max_abs_err | n_gt_1e4 |
|------|------|-----------------------|-------------|-------------|----------|
| CatBoost | branch_free | 8.356/14.486/104.7 | 36,508 | 2.55e-06 | 0 |
| CatBoost | soa | 5.090/5.632/76.1 | 285,760 | 9.95e-06 | 0 |
| CatBoost | soa_dedup | 2.546/2.704/54.6 | 143,308 | 9.95e-06 | 0 |
| CatBoost | soa_dedup_blend | 2.384/2.504/66.0 | 141,968 | 9.95e-06 | 0 |
| CatBoost | oblivious_simd | 3.146/3.326/100.6 | 151,872 | 2.79e-06 | 0 |
| CatBoost | oblivious_scalar | 3.126/3.266/62.2 | 152,000 | 9.95e-06 | 0 |
| CatBoost | oblivious_hybrid | 3.164/3.326/56.9 | 151,872 | 2.79e-06 | 0 |
| CatBoost | oblivious_hybrid_blend | 1.482/1.584/59.7 | 141,920 | 2.79e-06 | 0 |
| CatBoost | oblivious_simd_blend_regroup | 1.122/1.222/49.7 | 138,656 | 3.99e-06 | 0 |
| CatBoost | oblivious_hybrid_blend_regroup | 1.122/1.222/54.3 | 138,656 | 3.99e-06 | 0 |
| XGBoost | branch_free | 8.016/18.554/282.8 | 21,396 | 5.34e-05 | 0 |
| XGBoost | soa | 5.150/5.950/179.8 | 285,760 | 1.91e-06 | 0 |
| XGBoost | soa_dedup | 6.914/7.074/106.3 | 233,552 | 1.91e-06 | 0 |
| XGBoost | soa_dedup_blend | 6.614/6.774/352.7 | 232,944 | 1.91e-06 | 0 |
| XGBoost | oblivious_simd | unavailable: max k=33 exceeds oblivious LUT limit 20 | - | - | - |
| XGBoost | oblivious_scalar | unavailable: max k=33 exceeds oblivious LUT limit 20 | - | - | - |
| XGBoost | oblivious_hybrid | 8.316/19.476/155.6 | 38,112 | 5.72e-05 | 0 |
| XGBoost | oblivious_hybrid_blend | 8.076/19.136/138.7 | 38,112 | 5.72e-05 | 0 |
| XGBoost | oblivious_simd_blend_regroup | unavailable: max k=33 exceeds oblivious LUT limit 20 | - | - | - |
| XGBoost | oblivious_hybrid_blend_regroup | 8.096/19.036/344.8 | 38,112 | 5.72e-05 | 0 |
| LightGBM | branch_free | 14.546/19.236/116.2 | 35,332 | 1.10e-05 | 0 |
| LightGBM | soa | 5.110/6.212/81.0 | 285,760 | 7.80e-05 | 0 |
| LightGBM | soa_dedup | 6.814/6.972/335.5 | 221,184 | 7.80e-05 | 0 |
| LightGBM | soa_dedup_blend | 6.552/6.914/120.6 | 222,016 | 7.80e-05 | 0 |
| LightGBM | oblivious_simd | unavailable: max k=23 exceeds oblivious LUT limit 20 | - | - | - |
| LightGBM | oblivious_scalar | unavailable: max k=23 exceeds oblivious LUT limit 20 | - | - | - |
| LightGBM | oblivious_hybrid | 13.606/18.596/369.2 | 277,696 | 9.90e-06 | 0 |
| LightGBM | oblivious_hybrid_blend | 13.986/18.596/404.4 | 277,856 | 9.90e-06 | 0 |
| LightGBM | oblivious_simd_blend_regroup | unavailable: max k=23 exceeds oblivious LUT limit 20 | - | - | - |
| LightGBM | oblivious_hybrid_blend_regroup | 13.624/18.134/392.7 | 277,888 | 9.90e-06 | 0 |

判读：

1. **XGBoost `branch_free` 旧值 0.882 的根因**：旧脚本使用 XGBoost 默认 `min_child_weight=1`，500 棵树中 370 棵退化为深度 1 树桩（平均叶数 2.964，最大深度 5），`branch_free` 实际测的是浅树。改为 `min_child_weight=0, lambda=0` 后 500 棵树全部深度 6（平均叶数 23.27，fill 0.364，`.rodata` 21,396 B），同口径 `branch_free` 为 8.016/18.554，SoA 为 5.150/5.950，SoA p50 快 1.56x，旧值不能代表深度 6。
2. **LightGBM 深度修正**：旧配置 `num_leaves=31/63/127` 未设 `max_depth`，实际最大深度 15，故旧表记作“depth 15>12 无法运行 SoA”。设 `max_depth=6, num_leaves=64, min_child_samples=20, min_sum_hessian_in_leaf=0, min_split_gain=0` 后 499 棵深度 6 + 1 棵深度 5（fill 0.279，max k=23），SoA 可生成并实测 5.110/6.212，是三者中最快；`oblivious_hybrid` 13.606/18.596、`oblivious_hybrid_blend_regroup` 13.624/18.134、`branch_free` 14.546/19.236，均慢于 SoA，故“LightGBM 无法运行 SoA”仅适用于未限制深度的 legacy 配置。
3. **CatBoost 500 树 depth=6**：SoA 5.090/5.632，`oblivious_simd_blend_regroup` 与 `oblivious_hybrid_blend_regroup` 均为 1.122/1.222，相对 SoA p50 快 4.54x（降幅 78.0%）；`soa_dedup_blend` 2.384/2.504 次之。
4. **不可用与 auto 护栏**：XGBoost/LightGBM 深度 6 的最大 k 分别为 33/23，超过 oblivious LUT 的 k≤20 限制，`oblivious_simd`、`oblivious_scalar`、`oblivious_simd_blend_regroup` 不可用；`oblivious_hybrid*` 可生成，但 XGBoost 仅 2/500 棵、LightGBM 仅 20/500 棵树进入 k≤12 的 LUT，其余遍历树主导延迟，整体慢于 SoA。XGBoost/LightGBM 填充率 0.364/0.279 低于 `auto` 的 SoA 候选护栏 `fill>=0.5`，因此默认 `auto` 不会把 `soa` 放入候选；显式 `method="soa"` 在 `max_depth=6<=12` 下可直接生成并实测最快。
5. 全部已测方法 `n_gt_1e4=0`，最大绝对误差 1.91e-6~7.80e-5；三个模型同一轮基准中解析并校验树数与最大深度，结果 JSON `.var/bench/results-depth6-zen3.json` 存档（运行时不入库）。

#### 深度 6 生产方法 AWS Ice Lake 实测与跨 CPU 差异归因

同一套深度 6 模型与生产生成器（`.var/depth6_aws/`，远程 Ubuntu g++ 15.2.0，每配置 3 次独立重复中位数，单位 ns/tree）。AVX2 编译为 `-march=haswell -mavx2`，原生为 `-march=native`；本地 Zen3 为 `-march=native -mavx2`（g++ 13.3.0）：

| 模型 | 方法 | AWS AVX2 编译 p50/p99 | AWS 原生 p50/p99 | 本地 Zen3 p50/p99 |
|------|------|------------------------|------------------|-------------------|
| CatBoost | branch_free | 6.246/12.420 | 6.218/12.356 | 8.356/14.486 |
| CatBoost | soa | 6.970/7.222 | 6.728/7.012 | 5.090/5.632 |
| CatBoost | soa_dedup | 3.216/3.280 | 3.224/3.276 | 2.546/2.704 |
| CatBoost | soa_dedup_blend | 2.496/2.522 | 2.144/2.194 | 2.384/2.504 |
| CatBoost | oblivious_scalar | 3.198/3.220 | 3.200/3.216 | 3.126/3.266 |
| CatBoost | oblivious_simd | 1.946/1.972 | 2.144/2.174 | 3.146/3.326 |
| CatBoost | oblivious_hybrid | 1.948/1.974 | 2.146/2.174 | 3.164/3.326 |
| CatBoost | oblivious_hybrid_blend | 1.836/1.858 | 1.256/1.274 | 1.482/1.584 |
| CatBoost | oblivious_simd_blend_regroup | 1.348/1.396 | 0.986/1.054 | 1.122/1.222 |
| CatBoost | oblivious_hybrid_blend_regroup | 1.352/1.402 | 0.986/1.056 | 1.122/1.222 |
| XGBoost | branch_free | 5.252/15.644 | 5.410/15.402 | 8.016/18.554 |
| XGBoost | soa | 6.728/7.614 | 6.662/6.926 | 5.150/5.950 |
| XGBoost | soa_dedup | 8.642/8.982 | 8.586/8.870 | 6.914/7.074 |
| XGBoost | soa_dedup_blend | 8.472/12.938 | 8.390/8.784 | 6.614/6.774 |
| XGBoost | oblivious_hybrid | 5.296/15.762 | 5.306/15.500 | 8.316/19.476 |
| XGBoost | oblivious_hybrid_blend | 5.296/15.662 | 5.252/15.188 | 8.076/19.136 |
| XGBoost | oblivious_hybrid_blend_regroup | 5.258/15.622 | 5.330/15.600 | 8.096/19.036 |
| LightGBM | branch_free | 14.648/20.518 | 14.614/20.492 | 14.546/19.236 |
| LightGBM | soa | 6.862/7.104 | 6.764/6.954 | 5.110/6.212 |
| LightGBM | soa_dedup | 8.734/8.998 | 8.720/9.022 | 6.814/6.972 |
| LightGBM | soa_dedup_blend | 8.548/8.826 | 8.370/8.748 | 6.552/6.914 |
| LightGBM | oblivious_hybrid | 14.414/20.520 | 14.236/19.554 | 13.606/18.596 |
| LightGBM | oblivious_hybrid_blend | 14.482/20.346 | 14.304/20.438 | 13.986/18.596 |
| LightGBM | oblivious_hybrid_blend_regroup | 14.380/19.802 | 14.332/19.722 | 13.624/18.134 |

AWS 全部组合 `n_gt_1e4=0`，`max_abs_err` 与本地一致（1.91e-6~7.80e-5）。不可用方法同上（XGBoost/LightGBM 的 `oblivious_simd`、`oblivious_scalar`、`oblivious_simd_blend_regroup` 因 max k=33/23 超过 20）。AWS SMT 开/关对照差异 <1%。

跨 CPU 差异的核心原因（方向不一致，不能按绝对延迟跨机排名）：

1. **微架构与执行宽度**：Ice Lake 支持 AVX-512 与更宽执行端口，Zen3 为 8 通道 AVX2，单核频率/缓存层级不同（Zen3 每核 512 KiB L2、共享大 L3，AWS 2 vCPU 共享同一物理核 SMT）。CatBoost `oblivious_simd` 与 blend/regroup 在 AWS 原生更快（2.144、1.256、0.986 对 Zen3 3.146、1.482、1.122），`soa` 相反（6.728 对 5.090）。
2. **编译器与编译目标**：本地 g++ 13.3.0 `-march=native -mavx2`；AWS 为 g++ 15.2.0（本表 AVX2 目标 `-march=haswell -mavx2`、原生 `-march=native`）。同机 AWS 上原生目标也非全部更快：CatBoost regroup 由 AVX2 编译 1.348/1.352 降至原生 0.986，`oblivious_simd` 则由 1.946 升至 2.144。
3. **运行环境**：本地为 128 核共享主机、schedutil、measured sibling busy fraction；AWS 为 2 vCPU 空闲实例、无 cpufreq 目录。本地 Zen3 clean 结果仍受同机负载与频率变化影响，AWS 结果受 SMT 与实例噪声影响，两边都只能用同机同口径相对比较。
4. **模型与工作集**：深度 6 XGBoost `branch_free` `.rodata` 21,396 B，AWS 5.410、Zen3 8.016；XGBoost 在 AWS 上 `branch_free`、`oblivious_hybrid*` 约 5.25~5.41 快于 `soa` 6.662，在 Zen3 上 `soa` 5.150 最快、`branch_free` 8.016，出现同方法跨 CPU 排序反转。LightGBM `soa` 在两个 CPU 上都快于 `oblivious_hybrid*`（Zen3 5.110 对 13.606，AWS 6.764 对 14.236），`oblivious_hybrid*` 代码约 270 KiB、`branch_free` 约 35 KiB，均远大于 L1i，受 L2 行为支配。
5. **生成器实现**：本表为 8 通道 AVX2 生成器；`target_isa` 显式 AVX-512 16 通道生成器见下节实测，Ice Lake 深度 6 模型上不优于 8 通道（0.99x~1.15x）。

方法普适性结论：**机制跨 CPU 成立**（预广播 blend 特征供给在两个 CPU 上均快于 gather；CatBoost 上 regroup 在 Zen3 与 AWS 均进一步降低 p50；LightGBM 上 SoA 排序一致），但**绝对延迟与候选排序依赖目标 CPU、编译器和运行环境**（XGBoost 在 Zen3 选 SoA、在 AWS 选 `branch_free`/hybrid），因此生产默认 `auto` 必须在目标机器做构建期微基准，而不能写死全局最快方法。

深度 6 方法选用建议（依据上表同机实测）：

| 场景 | 推荐方法 | 取舍与依据 |
|------|----------|------------|
| 对称树、全树同 k≤20、fill≈1、float32+SIMD | `oblivious_simd_blend_regroup`；k 混合用 `oblivious_hybrid_blend_regroup` | CatBoost Zen3 1.122/1.222、AWS 0.986/1.054；`.rodata` 138,656 B 比 `oblivious_simd` 少 8.7%；`oblivious_hybrid_blend` 慢 1.32x，`soa_dedup_blend` 慢 2.12x |
| 非对称树、depth≤12、fill 中等、float32+SIMD | `soa`（显式传入；`auto` 的 fill≥0.5 护栏不收 SoA） | XGBoost Zen3 5.150/5.950、AWS 6.662/6.926；LightGBM Zen3 5.110/6.212、AWS 6.764/6.954；LightGBM 替代方法慢 2.66~2.85x |
| 仅追 p50 且目标为 Ice Lake（XGBoost） | `oblivious_hybrid_blend`（AWS 5.252 略快于 `soa` 6.662） | p99 15.188 高于 `soa` 6.926；Zen3 上 `soa` 5.150 明显更快，跨 CPU 稳定选 `soa` |
| p99 尾延迟敏感或跨 CPU 稳定 | `soa`；CatBoost 选 `oblivious_simd_blend_regroup` | XGBoost p99 Zen3 5.950、AWS 6.926；LightGBM 6.212/6.954；CatBoost 最快方法 p99 1.222/1.054 最低 |
| 只读体积或 I-cache 受限 | `branch_free`（CatBoost 36,508 B；XGBoost 21,396 B；LightGBM 35,332 B） | 任意深度可用、无 LUT；延迟非最低：CatBoost p50 为最快 7.45x，LightGBM 为 `soa` 2.85x |
| 无 AVX2 或 float64 目标 | CatBoost `oblivious_scalar`；XGBoost/LightGBM `branch_free` 或 `oblivious_hybrid` | CatBoost `oblivious_scalar` Zen3 3.126/3.266、AWS 3.200/3.216；XGBoost/LightGBM max k>20 无 `oblivious_scalar`；LightGBM `oblivious_hybrid` 13.606/18.596 略快于 `branch_free` 14.546/19.236，XGBoost 相反 |
| 高对称或高去重森林且需 SoA 兼容路径 | `soa_dedup_blend` | CatBoost Zen3 2.384/2.504、AWS 2.144/2.194，仍慢于 blend_regroup；XGBoost/LightGBM 上 `soa_dedup*` 慢于 `soa` |
| 不逐年手选方法 | `auto` | 静态护栏加目标机构建期微基准；CatBoost 选 `oblivious_simd` 候选，XGBoost/LightGBM depth6 选 `oblivious_hybrid` 候选；`fill<0.5` 且追 p50 时显式测试 `soa` |

#### 目标 ISA 参数化 (`target_isa`) 与 AVX-512 16 通道实现

`gen_header` / `build_so` / `select_method` / `analyze_auto_selection` 新增简洁参数 `target_isa`（`auto`/`avx2`/`avx512`/`scalar`）：

- `auto` 读取 `/proc/cpuinfo`：有 AVX2 用 8 通道 `avx2`，否则 `scalar`；即使在 AVX-512 机器上也选 8 通道（Ice Lake 深度 6 实测 16 通道不更快，见下节），`-march=native` 仍让编译器把 AVX2 源码的 blend 降为 EVEX 指令。
- `avx2`：8 通道 `__m256` 生成器，编译 flags `-O3 -march=native -mavx2` 等。
- `avx512`：显式 16 通道 `__m512` 生成器（仅 float32），gather 用 `_mm512_i32gather_ps`，blend 用编译期掩码 `_mm512_mask_blend_ps` + `_mm512_cmp_ps_mask` + `_mm512_mask_add_epi32`；编译 flags `-O3 -march=native -mavx512f -mavx512vl`。
- `scalar`：`auto` 不选 SIMD LUT 方法；显式指定 SIMD 固定方法（`soa`、`oblivious_simd*`、`oblivious_hybrid_blend*`、`soa_dedup*`）抛 `ValueError`。
- 显式 `supports_avx2`/`supports_avx512` 仍保留用于确定性测试，但不能与 `target_isa` 同时传入。

#### AVX-512 16 通道 AWS Ice Lake 实测

同一 AWS Xeon Platinum 8375C（Ice Lake）上用 `-march=native` 编译 8 通道与 16 通道两套深度 6 生成器（每配置 3 次独立重复中位数，ns/tree；全部方法 `n_gt_1e4=0`，最大绝对误差 1.91e-6~7.80e-5）。表中仅列受生成器宽度影响的方法，`soa`/`branch_free` 等与 `target_isa` 无关的方法不重复列出：

| 模型 | 方法 | 8 通道 p50/p99 | 16 通道 p50/p99 | 16/8 p50 |
|------|------|----------------|-----------------|----------|
| CatBoost | oblivious_simd | 2.144/2.174 | 2.170/2.204 | 1.01x |
| CatBoost | oblivious_simd_blend_regroup | 0.986/1.054 | 1.138/1.202 | 1.15x |
| CatBoost | oblivious_hybrid_blend_regroup | 0.986/1.056 | 1.138/1.200 | 1.15x |
| CatBoost | oblivious_hybrid_blend | 1.256/1.274 | 1.418/1.438 | 1.13x |
| CatBoost | oblivious_hybrid | 2.146/2.174 | 2.174/2.208 | 1.01x |
| XGBoost | oblivious_hybrid | 5.306/15.500 | 5.284/15.398 | 1.00x |
| XGBoost | oblivious_hybrid_blend | 5.252/15.188 | 5.268/15.226 | 1.00x |
| XGBoost | oblivious_hybrid_blend_regroup | 5.330/15.600 | 5.266/15.366 | 0.99x |
| LightGBM | oblivious_hybrid | 14.236/19.554 | 14.302/19.970 | 1.00x |
| LightGBM | oblivious_hybrid_blend | 14.304/20.438 | 14.384/20.134 | 1.01x |
| LightGBM | oblivious_hybrid_blend_regroup | 14.332/19.722 | 14.468/20.666 | 1.01x |

判读：

1. 16 通道 AVX-512 生成器在 Ice Lake 上数值正确（误差门限内、超限样本 0），深度 6 模型上没有任何方法比 8 通道快：CatBoost 慢 1.01x~1.15x，XGBoost 与 LightGBM 在 0.99x~1.01x 内（视作持平）。
2. 宽度惩罚随 LUT 覆盖树数增加：CatBoost 500/500 棵全走 LUT，16 通道的 512-bit mask blend/gather 与 16 树分组更慢；XGBoost 深度 6 仅 2/500 棵、LightGBM 20/500 棵进入 k≤12 表，其余走遍历路径，生成器宽度几乎不影响延迟。旧配置（XGBoost 浅树 LUT 覆盖高、LightGBM 31/63/127 depth 15）曾测得 1.01x~1.66x 慢，不能与深度 6 表混用。
3. 同一 `-march=native` 下 8 通道 blend 已由编译器降为 EVEX `vblendmps`（ymm 宽度），加宽到 512-bit 不缩短层间关键路径；无 PMU（Nitro 不暴露 CPU PMU）故只能确认结果，不能定量拆分微架构原因。
4. 因此 `target_isa="auto"` 固定选 8 通道（有 AVX2 时），16 通道保留为显式 `target_isa="avx512"` 供实验与特殊场景使用，不由 auto 自动启用。

## 当前 auto 选型逻辑

1. 静态护栏计算 LUT k 直方图、累积字节、`padded_simd_lut_bytes`、SoA 填充率与深度、层去重统计（`d1_share`/`symmetry_score`/`estimated_dedup_bytes`）。
2. 可行候选：`branch_free` 恒有；LUT 条件满足时加入 `oblivious_simd/scalar`（同 k 或 padded 字节在预算内）或 `oblivious_hybrid`（混合 k 不补齐），AVX2 时加 `oblivious_hybrid_blend`/`oblivious_hybrid_blend_regroup`，同 k 或 padded 预算内再加 `oblivious_simd_blend_regroup`；SIMD 目标且 float32 且 SoA 护栏满足时加 `soa`；去重判据、深度、float32、AVX2、dedup 预算满足时加 `soa_dedup`/`soa_dedup_blend`。
3. 默认 `measure=True` 时在目标机器上编译并计时每个候选，取最快方法；因此不同 CPU 上最终选型自动适配，不需要手工硬编码机器规则。

## 局限性与已知边界

1. **硬件与并发干扰**：上述绝对延迟只在所列 CPU/绑核/兄弟核负载下成立。SMT 兄弟核繁忙会让 max 尾延迟放大一个数量级；性能对比必须固定 CPU、记录 governor 与兄弟核 busy fraction。
2. **权限与硬件性能计数器限制**：本机 Zen3 `perf_event_paranoid=4` 且 `scaling_governor`、`smt/control` 不可写；AWS 目标机 root 可将 `perf_event_paranoid` 设为 `-1` 并实际开关 SMT（SMT 开/关 p50/p99 无显著差异，见阶段 6），但 Nitro 实例不暴露 CPU PMU 设备，`perf stat` 硬件事件仍报 `No supported events`，因此仍不能声称 L1/L2 miss/分支计数器结论。本地 performance 调频 (c) 与本地关闭 SMT (b) 仍缺权限，目标机无 cpufreq 目录。
3. **AVX-512**：本机 Zen3 无 AVX-512；AWS Xeon Platinum 8375C（Ice Lake）已完成 16 通道生成器的数值与性能验证（误差门限内、`n_gt_1e4=0`）。深度 6 模型上 16 通道不优于 8 通道：CatBoost 慢 1.01x~1.15x，XGBoost 与 LightGBM 在 0.99x~1.01x 内；`auto` 因此选 8 通道，16 通道仅显式 `target_isa="avx512"` 启用。
4. **方法适用边界**：
   - `soa` / `soa_dedup` / `soa_dedup_blend` 仅 float32 + SIMD 目标（AVX2 或显式 AVX-512），且 `depth<=12`；旧配置 LightGBM 未设 `max_depth` 时实际 depth 15 不满足，但设 `max_depth=6` 后 depth 满足、SoA 可显式运行并为深度 6 三模型中该模型最快（fill=0.279 仍低于 auto 的 fill>=0.5 候选护栏，故 auto 不选它）。
   - LightGBM compact 去重路径是标量 per-tree，无 SIMD feature supply，故 `soa_dedup_blend` 不可用。
   - `oblivious_simd` 会把混合 k 森林补齐到 `2^max_k`，只能用同 k 或 padded 预算内；混合 k 森林应使用 `oblivious_hybrid`/`oblivious_hybrid_blend`/`oblivious_hybrid_blend_regroup`。
   - `*_blend_regroup` 只在 SIMD 目标（AVX2 8 通道 / AVX-512 16 通道）+ float32 的 blend 特征供给路径重排树组，减少 blend 指令数，不减少 LUT 内存；标量、gather 与无 SIMD 环境无收益。
   - `soa_dedup` 的叶表按最大深度补齐，深度大或树多时内存上升；已用 `estimated_dedup_bytes` 做预算门禁，但估算与实际编译产物可能有<5% 偏差，最终以 `.rodata` 实测为准。
5. **性能与精度 tradeoff**：float32 误差典型 1e-06~1.1e-05；需要严格双精度时用 `accum_double`（p50 约慢 5%~10%，误差可到 8.4e-08）。partial4、uint16/int16 量化、深度/尾部树截断等近似或折中方案均已实测证伪或淘汰，不作为默认路径。
6. **旧文档数值**：`ADVANCED_METHODS.md`、`METHOD_BEST_SCENARIOS.md`、`treemodel2cpp_benchmark_summary.md` 中的旧延迟来自早期硬件/模型/编译口径，不能与新表混排。
7. **多线程与批量**：单样本绑核场景下多线程普遍恶化 p99，不设默认、不新增多线程 API；跨样本 8 通道批量仅在批量 ≥16 时有约 4.6~5.7 倍吞吐收益，属于批量调用口径，不纳入单样本 `predict` 默认路径。
8. **AVX-512 编译目标风险**：AVX2 8 通道生成器在 Ice Lake 上用 `-march=icelake-server` 编译不保证更快（`oblivious_simd` 实测慢约 11.0%，blend_regroup 更快），16 通道生成器在深度 6 模型上也不快于 8 通道；发布前必须在目标机 benchmark，不能只凭 `-march=native` 或 AVX-512 可用性假定最快。

## 批注有效性梳理与 CPU/环境依赖边界

本页对应的 Notion 主页面共收到 17 条页面级批注，每条批注均在对应讨论线程完成回复与回读。判定分三档：有效指建议已采纳且实测支持；部分有效指方向成立但具体方案或预期被修正；无效指子命题经实测或结构分析否定。最终 12 条有效、5 条部分有效、无整体无效项；判定依据为统一口径实测、真实模型复核与阶段 6 AWS Ice Lake 目标机验证。

| 编号 | 批注主题 | 判定 | 依据与当前结论 | 环境依赖 |
|------|----------|------|----------------|----------|
| 1 | 补充检查 oblivious_simd | 有效 | 统一口径 3.15 ns/tree 低于 soa 5.03，已进入构建期候选；外部口径 2.15 与 4.26 不可直接比较 | 延迟绝对值依赖 CPU 与编译 |
| 2 | E4 批量口径 | 有效 | 8 通道批量不小于 16 时快 4.6~5.7 倍；16 通道生成器已实现，深度 6 模型上不优于 8 通道（0.99x~1.15x） | 批量幅度仅本机实测；16 通道实测仅 AWS Ice Lake |
| 3 | E0 瓶颈分类 | 有效 | 特征值换常数 0.70 对 3.15，支持依赖链受限；硬件计数器不可用 | 计数器证据依赖 PMU |
| 4 | E8 查找表压缩与部分对称化 | 部分有效 | 非对称树 2^k 个键无法用完美哈希降到 O(L)；值去重省内存但未入默认 | 命中计数不可得，以工作集与计时替代 |
| 5 | E7 构建期实测替代静态 auto | 有效 | 静态规则最坏遗憾 3.253，49/96 超 1.5；接入后真实模型最大 1.006 | 选型按目标机实测，随 CPU 变化 |
| 6 | 真实模型复核与 E9 近似路线 | 有效 | 真实模型填充率已报；E9 全部未过精度门限并淘汰 | 精度门限结论跨机一致 |
| 7 | 数据量比例、遍历顺序、累加与诊断 | 部分有效 | 字节比例近似成立；double 误差 8.44e-8 未达 1e-9；遍历与统计已补 | 延迟比例与遍历收益依赖 CPU |
| 8 | S2 gather 对标量 load | 部分有效 | LightGBM 标量 p50/p99 更低；CatBoost gather p50 更低，未替换默认 | 方法排序依赖模型与 CPU |
| 9 | S4 有效 k 与 S5 量化 | 有效 | S4 可降位占比 0.40% 与 0.65%，无冗余位；S5 误差 2.50e-4 超门限淘汰 | 结论由模型结构决定，跨机一致 |
| 10 | S6 double 累加 | 部分有效 | 误差降至 8.44e-8，剩余来自叶值 float32；延迟未改善，设为可选 | 延迟变化依赖编译器与 CPU |
| 11 | S9 soa 按层去重 | 有效 | CatBoost 六层全广播，p50 5.03 降至 2.52；LightGBM 与 XGBoost 未获益 | 收益依赖模型结构与 CPU 缓存 |
| 12 | S7 多线程 | 有效 | 绑核组 p99 全部恶化；仅不绑核两档达 1.5 倍，不设默认 | p99 依赖调度、cgroup 与 SMT |
| 13 | 摘要改为三段 | 有效 | 已改为三段并前置真实模型结论，测试项数移至正确性节 | 无 |
| 14 | 加速原理首段改写与去重 | 有效 | 首段改为数据搬运量与依赖链；定义节压缩为方法一句话 | 无 |
| 15 | 删除不可比辩解句 | 有效 | 已删除，保留统一口径说明 | 无 |
| 16 | 压缩编译选项段 | 部分有效 | 压缩已采纳；soa 实际先试 -Ofast 再试 -O3，按实现修正 | 编译选项收益依赖 CPU 与编译器 |
| 17 | 标题改为研究主题式 | 有效 | 已改为含延迟、数据体积与精度的研究主题式标题 | 无 |

被实测或结构分析否定的具体子命题有七项，见下表；批注判定中 12 条有效、5 条部分有效，无整体无效项。

| 编号 | 被否定子命题 | 实测或结构依据 | 影响 |
|------|----------------|------------------|------|
| 1 | 非对称树完美哈希压缩（E8） | 非对称树全路径展开保留 2^k 个键；完美哈希压缩键值映射，不能把键数降到 O(L) | 仅值去重与两级块可减内存，未入默认 |
| 2 | CatBoost 标量 load 更快（S2） | CatBoost gather p50 3.17 低于标量 3.81；LightGBM 三档标量 p50/p99 更低 | 方法排序依赖模型；现有 oblivious_simd 仅保留 gather，不替换默认 |
| 3 | double 累加误差达 1e-9（S6） | 四种方法 double 累加误差均为 8.44e-8，剩余来自叶值 float32 存储 | 未达 1e-9；默认保持 float32，仅提供可选参数 |
| 4 | 量化与截断近似（S5、E9） | S5 uint16 最大绝对误差 2.50e-4；E9 int16 叶值、深度截断与尾部树截断全部未过门限，最大绝对误差 2.34e-4~2.55 | 门限为相关系数不低于 0.9999 且最大绝对误差不高于 1e-6，全部淘汰 |
| 5 | 绑核多线程改善 p99（S7） | 绑核组 p99 全部恶化；不绑核仅 1000 棵树 2 线程与 5000 棵树 4 线程 p99 改善 1.55 倍与 1.83 倍 | 不设默认、不新增接口 |
| 6 | 按字节线性外推延迟 | soa 与 oblivious_simd 的 ns/字节为 1.76e-5 与 2.07e-5；S9 去重接近按比例预测的 2.7，但 LightGBM dedup_compact 只读约 2.49 MB、p50 18.62 未随字节下降 | 延迟还受依赖链与数据布局影响，不能仅按字节外推 |
| 7 | 外部口径数值直接比较 | 旧文档 2.15 与本页 4.26 的模型、机器、编译与计时口径未对齐；本页统一口径 oblivious_simd 3.15 对 soa 5.03 | 不同口径只并列陈述，不作优劣排名 |

### CPU 或环境依赖边界

| 项目 | 依赖因素 | 实测证据 | 结论边界 |
|------|----------|----------|----------|
| 绝对延迟数字 | CPU 型号、频率、负载、编译器与编译目标 | CatBoost oblivious_simd 在本机 3.15、在 Ice Lake 2.14；e1_blend 为 1.62 对 1.81；soa_dedup 为 2.52 对 3.18 | 只在同机同口径内比较，不跨机排名 |
| 编译目标与编译器版本 | 指令集目标与 g++ 版本 | 同机 Ice Lake 目标编译 oblivious_simd 2.14、AVX2 目标编译 1.93。原生 g++ 15.2 对交叉 g++ 13.3：branch_free 6.22 对 6.51，XGBoost oblivious_simd 5.61 对 6.11 | 不能假定 `-march=native` 或新编译器更快，发布前在目标机实测 |
| SMT 与兄弟核负载 | SMT 开关、兄弟核忙闲与系统负载 | 本机 E5 空闲物理核使 p99 16.93 降至 3.79、max 877.57 降至 77.55；AWS SMT 开关 oblivious_simd 为 2.14/2.17 对 2.14/2.18 | E5 兄弟核归因仅限本机高负载；AWS 空闲单核 SMT 开关差异在 2% 以内 |
| 频率调节与调度 | scaling_governor 与 cgroup CPU 配额 | 本机 schedutil 不可写；AWS 无 cpufreq 目录；S7 cgroup 配额 100000 | performance 调频仍阻塞，多线程 p99 不外推 |
| 硬件性能计数器 | CPU PMU 与 perf_event_paranoid | 本机参数为 4；AWS root 设为 -1 后仍报 No supported events | 无 IPC、缓存与分支缺失结论，仅用纯计时与工作集解释 |
| 指令集与生成器实现 | AVX2 与 AVX-512 可用性 | Zen3 无 AVX-512；AWS Ice Lake 16 通道生成器误差超限样本 0，深度 6 模型 p50 相对 8 通道为 0.99x~1.15x（不更快）；自动选型默认 8 通道 | SIMD 方法需 AVX2；16 通道显式 opt-in，不由 auto 启用 |
| 多线程尾延迟 | 绑核、调度、cgroup 与 SMT | S7 绑核组 p99 全部恶化；不绑核仅两档达 1.5 倍；逐样本最大差为 0 | 不设默认、不新增接口；p99 数值仅本机口径 |
| 自动选型结果 | 目标机构建期微基准 | 真实模型最大遗憾 1.006；XGBoost 由静态 oblivious_simd 改为 branch_free | 选中方法随目标机变化，不写死全局默认 |
| 批量吞吐幅度 | 跨样本实现与 CPU | depth 6/10 批量不小于 16 时快 4.6~5.7 倍；仅本机 1000 树合成模型 | 批量幅度不作跨机保证，单样本口径不变 |

依赖硬件或权限的项目保持阻塞：perf 硬件计数器需物理机（bare-metal）或 PMU 实例（Nitro 无 CPU PMU），16 通道更慢的微架构定量拆分因此无法验证；performance 调频需 cpufreq 写权限，本机关闭 SMT 需 root 权限。

### 可跨环境重复的可靠结论

| 类别 | 可靠结论 | 跨环境验证证据 |
|------|----------|----------------|
| 预测正确性 | 全部转换产物输出正确 | 本地 Zen3、AWS 交叉 ICE/AVX2、AWS 原生 GCC 15 与 SMT 开关下 n_gt_1e4=0、corr=1；float32 误差 9.54e-7~1.14e-5，double 8.44e-8；等价求和变体逐样本最大差 0 |
| 数据表规模与结构规律 | 只读字节由模型结构与生成器决定；LUT 每项 4 字节、共 2^k 项；k 与填充率由模型统计 | CatBoost soa 285,760 B、branch_free 36,508 B；原生与交叉产物差不超过 136 B（小于 0.11%）；旧配置填充率 CatBoost 100%、XGBoost 9.26%、LightGBM 约 0.03%，深度 6 重测 XGBoost 36.4%、LightGBM 27.9% |
| 算法结构与理论边界 | 非对称树全路径展开保留 2^k 个键；有效 k 无冗余位；近似路线未过门限 | E8 键数分析；S4 可降位占比 0.40% 与 0.65%；E9 各变体全部淘汰 |
| 同机相对排序 | 同机、同编译目标、同计时口径内 3 次重复中位数可复现 | 本机与 AWS 各自对比均按此口径；跨机排序不保证一致 |
| 依赖链机制方向 | 特征供给与依赖链是主要矛盾，预广播 blend 在两个 CPU 上均快于 gather | 本机 gather 3.17 对 blend 1.62；AWS 2.14 对 1.81；特征值换常数 0.70 对 3.15 |
| 近似方案淘汰 | int16/uint16 量化、深度截断、尾部树截断未同时满足相关系数与最大绝对误差门限 | S5 最大误差 2.50e-4；E9 各变体全部失败，不纳入生成器 |
| 精度误差量级 | float32 累加误差约 1e-5，double 累加约 8.44e-8，剩余来自叶值 float32 存储 | 本地与 AWS 一致，超 1e-4 样本数均为 0 |

上述可靠结论由模型结构、算法与确定性求和决定，在已验证的 x86-64 CPU 与编译目标上保持一致。环境依赖表中的延迟、排序与选型结论受 CPU、编译器与调度环境影响，只在对应环境内成立。以下边界不属于 CPU 依赖，但同样限制外推：合成满二叉树填充率 100%，旧配置 LightGBM 填充率约 0.03%、深度 6/num_leaves=64 重测填充率 27.9%，合成加速比只作方法说明；不同口径数值不纳入本文表格对比。

## 其他机器复现与结果合并

1. 安装依赖并准备环境：Python 3.10+、`g++`（启用 AVX2）、`numpy`、`scikit-learn`、`catboost`、`lightgbm`、`xgboost`。
2. 在仓库根目录执行：

```bash
python3 tools/benchmark_variants.py --output .var/bench/results-$(hostname).json
# AVX-512 机器上同机对照 AVX2 编译目标：
python3 tools/benchmark_variants.py --flags "-std=c++17 -O3 -march=haswell -mavx2 -fno-omit-frame-pointer" \
    --output .var/bench/results-$(hostname)-avx2.json
```

脚本使用与本文相同的模型种子、编译 flags、预热/重复/计时口径，输出每个模型 × 方法的 p50/p99/max、`.rodata`、`max_abs_err`、objdump 指令计数（含 `avx512_zmm_or_mask_count`）与环境信息（CPU、governor、SMT、perf paranoid、g++ 版本、实际编译 flags）。`--flags` 可覆盖共享库编译参数以对比不同指令集目标；脚本默认所有产物落在 `.var/bench/`，不写系统临时目录。

3. 对比必须保证：同一模型种子与划分、同一编译 flags、同一绑核/预热/重复设置；只比较同表同行的机器结果，不跨口径比较。
4. 合并建议：对每台机器分别记录结果，按 CPU 型号分组取方法间排序；若新机器上某候选在 CatBoost/XGBoost/LightGBM 三类模型都稳定优于当前候选，并给出 ≥3 次重复的统计结果，再调整 `auto_plan.py` 判据或候选集合，并在本文档表格新增一行（附机器环境）。不要在未复测前把单机结论写成全局默认。
5. **支持 AVX-512 的机器**：`-march=native` 会自动启用 AVX-512，`benchmark_variants.py` 可直接运行；默认生成器仍为 AVX2 8 通道 intrinsics（16 通道需显式 `target_isa="avx512"`，见阶段 7），实测新编译目标可能反而略慢（阶段 6：`oblivious_simd` 慢约 11.0%），必须与 AVX2 目标编译在同一机器对照（如 `-march=haswell -mavx2`），再决定是否合并结果。若目标机无编译器，可在其他机器用目标 flags 编译后上传运行，并记录目标机 `lscpu`、glibc、`taskset` 与编译 flags。
6. `auto` 本身在构建期对目标机器实测可行候选，因此普通用户无需手工合并结果：直接在目标机器使用默认 `auto` 即可获得该机器最优可行方法；`benchmark_variants.py` 的结果用于审计、对比和推动新候选/判据。

## BLOCKED 清单与解锁判据

| 项目 | 阻塞原因 | 解锁判据 | 解锁后动作 |
|------|----------|----------|------------|
| perf 硬件计数器 | 本机 `perf_event_paranoid=4`；AWS root 已设 `-1` 但 Nitro 无 CPU PMU 设备，`perf stat -e cycles,instructions,cache-misses` 报 `No supported events` | 使用 bare-metal 或暴露硬件 PMU 的实例/权限 | 采集 cache miss/branch 计数并与工作集推断交叉验证 |
| 阶段 4 (c) performance 调频 | `scaling_governor` 不可写（schedutil） | root/运维写入或授权 | 重跑 E5 四环境确认 governor 影响 |
| 阶段 4 (b) 本机关闭 SMT | 本机 `smt/control` 不可写（AWS root 已解锁并完成 SMT 开/关对照，无显著 p50/p99 差异） | 本机由运维/root 关闭 SMT | 如需本机口径对齐，在本机重测 busy fraction |
