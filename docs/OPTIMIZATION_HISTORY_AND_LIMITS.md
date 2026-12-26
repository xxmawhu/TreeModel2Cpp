# 优化过程、局限性与其他机器复现指南

本文档记录 treemodel2cpp 推理性能优化的完整过程、已实测结论、失败方案与已知边界，并提供其他机器复现、对比和合并结果的统一流程。历史文档（`ADVANCED_METHODS.md`、`METHOD_BEST_SCENARIOS.md`、`treemodel2cpp_benchmark_summary.md`）中的旧数值来自不同模型/硬件/编译口径，不能与本文表格直接比较。

## 编号、术语与指标约定

- 实验编号统一用 E 编号：E1 预广播 + blend 特征供给，E2 层条件去重，E3 去重与 blend 纳入生成器和 `auto`，E4 跨样本批量吞吐，E5 尾延迟来源，E6 双精度累加折中（含 `partial4`），E7 构建期微基准替代静态选型，E8 查找表压缩与部分对称化，E9 近似路线。单点实验 S2/S4/S5/S6/S7/S9 与依赖链诊断 P6 保留在阶段 5B。方案一指定静态规则选型，方案二指目标机构建期微基准选型（`auto_bench.py`），正文不再使用 P1~P5 占位编号。
- 正文接口名写全称（`oblivious_simd_blend_regroup`、`oblivious_hybrid_blend_regroup` 等）；表格可简写，简称在表注定义：`blend_regroup` 指 `oblivious_simd_blend_regroup`（混合 k 表注另行说明），`hybrid_regroup` 指 `oblivious_hybrid_blend_regroup`。
- 中文指标名统一：填充率（fill，总叶数 / (树数 × 2^max_depth)）、最大 k（max k，单棵树唯一 `(feature, threshold)` 对数上限）、distinct 特征数 `d`（同一树组同一层出现的不同特征数）、只读字节（`.rodata`）。
- 实验代号 E1~E9、S2~S9、P6 在正文直接使用；表格中的 `ymm8`/`ymm16`/`zmm16` 分别指 256 位 8 树组、256 位 16 树组、512 位 16 通道生成器。

## 统一基准口径

以下口径是本文所有表格与 `tools/benchmark_variants.py` 的默认口径：

- 模型：sklearn `load_breast_cancer`（30 特征，`train_test_split(test_size=100, random_state=42, stratify=y)`，469/100 划分），100 个测试样本
  - 主模型：CatBoost `iterations=500, depth=6, learning_rate=0.1, random_seed=42`（500 棵深度 6）
  - 对照：XGBoost `num_boost_round=500, max_depth=6, eta=0.1, seed=42, min_child_weight=0, lambda=0, nthread=1`（500 棵全部深度 6；旧脚本使用默认 `min_child_weight=1`，在 469 样本上后期 Hessian 衰减退化为 370 棵深度 1 树桩、最大深度仅 5，平均叶数 2.964）
  - 对照：LightGBM `num_boost_round=500, max_depth=6, num_leaves=64, learning_rate=0.1, seed=42, num_threads=1, min_child_samples=20, min_sum_hessian_in_leaf=0, min_split_gain=0`（499 棵深度 6 + 1 棵深度 5；旧配置 `num_leaves=31/63/127` 未设 `max_depth`，实际最大深度 15）
  - 历史名称 `lightgbm_31/63/127` 保留旧参数（未设 `max_depth`、默认 Hessian 下限），仅用于复现旧表；新基准默认模型为 `catboost,xgboost,lightgbm_d6`
- 编译：`g++ -std=c++17 -O3 -march=native -mavx2 -fno-omit-frame-pointer`（生产 `build_so` 的候选 flag 可能不同，对比时必须使用同一组 flag）
- 计时：`taskset -c 0`，C++ `clock_gettime(CLOCK_MONOTONIC)` 逐样本计时，每轮 100 样本，预热 200 轮全量，3 次独立重复，每次 2000 轮 × 100 样本；同时记录每次重复的 min/max 区间与兄弟核忙占比
- 指标：单样本耗时 / 树数得到 ns/tree；报告 p50、p99、max 的 3 次重复中位数；不扣循环基线；差异小于 3 次重复区间的格子在区间表中标注为不可区分
- 正确性：与 Python 框架 raw score 对比 max_abs_err（float32 输出允许 < 1e-4），并检查 objdump 指令计数（`vgather*`、`vblendvps`、向量/标量总指令数）与 `.rodata` 字节数；误差统计扩展到全部 569 个 breast_cancer 样本与 10,000 个压力样本，报告最大值与 99.9 分位
- 机器信息必须随结果记录：CPU 型号、lscpu 关键字段（Thread(s) per core、Core(s) per socket、Socket(s)）、SMT 状态、scaling_governor、perf_event_paranoid、g++ 版本、CPU 绑核与测量期间兄弟核忙占比
- 两台主测机器 lscpu：本地 AMD EPYC 7543 128 线程（Thread(s) per core=2、Core(s) per socket=32、Socket(s)=2、L1d 2 MiB×64、L2 32 MiB×64、L3 512 MiB×16）；AWS Intel Xeon Platinum 8375C 2 vCPU（Thread(s) per core=2、Core(s) per socket=1、Socket(s)=1，两个 vCPU 为同一物理核的两个 SMT 线程）。兄弟核忙占比：本地表 24 中位 0~0.101，空闲重测 ≤0.101；AWS 表 25 ≤0.027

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

上表 p99 21.360 与 max 1266.356 来自兄弟核繁忙口径；E5 已证明本机 p99/max 主要由 SMT 兄弟核干扰主导。在兄弟核空闲条件（忙占比 ≤0.15，double 组单次最高 0.143）重测 3 次重复：

| 变体 | p50 中位 [min,max] | p99 中位 [min,max] | max 中位 | 只读字节 | 最大绝对误差 |
|------|--------------------|--------------------|----------|----------|--------------|
| float32（生产 `oblivious_simd`） | 3.166 [3.166, 3.166] | 4.710 [4.468, 4.948] | 135.954 | 151,872 | 2.786e-06 |
| double（`accum_double`） | 3.466 [3.448, 3.486] | 5.108 [4.388, 7.716] | 104.918 | 151,872 | 8.444e-08 |
| `partial4` | 3.186 [3.186, 3.186] | 3.368 [3.366, 4.248] | 110.808 | 151,872 | 1.943e-06 |

空闲重测后 `partial4` 的 p99 与 float32 比值 3.368/4.710=0.715，低于判据 1.5 倍；p50 3.186 接近 float32 的 3.166（+0.6%），最大绝对误差 1.943e-06 介于 float32 的 2.786e-06 与 double 的 8.444e-08 之间。按评论建议将其重新评估为「精度优于 float32、延迟接近 float32」的可选中间项，但默认仍保持 float32，不改变 `accum_double` 显式参数入口；表中淘汰依据仅适用于原兄弟核繁忙口径。max 仍受调度抖动影响，不作为该变体的淘汰判据。

### 阶段 5B：单样本单点实验（S2/S4/S5/S7/S9/P6）

以下实验在统一口径（CatBoost 500 树 depth=6）下进行，未纳入默认 API 的结论保留为负结果：

- **P6 依赖链诊断**：特征值换常数 p50/p99 0.70/0.96 ns/tree，阈值换常数 3.11/4.87，组间交织 2 组 2.94、4 组 2.75，按深度遍历 3.73（慢于按 8 树组 3.17），支持延迟主要受每层依赖链约束；perf 硬件计数器因 `perf_event_paranoid=4` 不可用（BLOCKED）。
- **S2 特征供给替换**：objdump 确认 CatBoost gather 版 6 处 `vgatherdps`，标量 load+insert 与索引外提 0 处。CatBoost p50/p99：gather 3.166/4.848、标量 3.806/4.088、外提 3.788/4.068，误差均 2.786e-06；LightGBM 31/63/127：gather 2.453/4.860、2.499/4.883、3.529/5.043，标量 2.362/4.197、2.339/4.217、2.453/4.929。CatBoost gather p50 更低但 p99 更高，LightGBM 标量 p50/p99 更低；现有 `oblivious_simd` 只有单一 gather 实现，不替换，记为按模型选型候选。
- **S4 有效 k（逐位独立性）**：CatBoost 删除前 k=6 共 500 棵，删除后可降位仅 2 棵（0.0040），LUT 128,000→127,496 B，延迟 3.45/4.81 ns/tree，与删除前逐样本最大绝对差 1.78e-15；LightGBM 310 棵 eligible 树可降位 2 棵（0.00645），LUT 66,576→62,224 B。均低于 30% 门限，记「本模型无冗余位」，不纳入生成器。
- **S5 uint16 LUT 量化（淘汰）**：LUT 128,000→64,000 B，scale=1.4727e-5；p50/p99 3.606/4.93~5.11，float64 对照 3.466/4.85~5.09；uint16 max_abs_err=2.504e-4 超过 2e-5 门限（23 个样本超限），判定淘汰；后续 E9 int16 叶值同样未过门限。
- **S6 双精度累加（保留可选参数）**：四种方法 double 累加误差均 8.444e-8（float32 为 9.949e-6/2.548e-6/9.949e-6/2.786e-6，剩余误差来自叶值 float32 存储）；延迟基本不变或略升（soa 5.030→5.030、branch_free 8.536→9.00、oblivious_scalar 3.146→3.21、oblivious_simd 3.146→3.47 ns/tree），默认保持 float32，新增 `gen_header`/`build_so` 可选参数 `accum_double`（`cstyle=True` 不支持）。S6 soa accum_double 只读字节 285,692 与表 6 soa 285,760 差 68 B。两者数据表 `fi_d0..5`/`th_d0..5`/`lv` 净字节同为 285,500 B；差值来自编译器生成常量与对齐填充，随累加代码形态变化，与原生/交叉产物差 ≤136 B 同属代码生成差异，不是数据表差异。
- **S7 多线程森林切分（不设为默认）**：500/1000/5000 树 × N=1/2/4 × 绑核/不绑核 × 3 次，全部方案与单线程最大绝对差=0。p99 改善 ≥1.5 倍仅 1000 树不绑核 N=2（9.057→5.841，1.55 倍）与 5000 树不绑核 N=4（7.694→4.198，1.83 倍）；绑核组 p99 全部恶化（500 树 N=1 5.03→N=2 18.052→N=4 21.14，5000 树 N=1 7.416→N=2 25.137→N=4 19.442），max 抖动达数微秒；不设为默认、不新增多线程 API。
- **S9 按层去重（初版）**：CatBoost 每层 d_i 均为 d=1，dedup p50/p99 2.524/3.788、rodata 143,308 B、err 9.949e-6，快于 oblivious_simd 3.146/4.788 与 soa 285,760 B；compact 5.09/11.18、160,528 B。旧配置 LightGBM（未设 max_depth，实际全局深度 15>12）不可生成，hybrid 基线 2.522/2.453/3.622，dedup_compact 18.62/18.32/18.52、~2.48~2.50 MB 更慢；设 `max_depth=6` 后 SoA 可生成且实测最快（见阶段 7 深度 6 重测）。XGBoost 旧浅树 soa 4.168/141,760 B、dedup 5.43、compact 3.648、hybrid 1.282 最快。后续阶段 1~2 将去重与 blend 纳入生成器与 benchmark 候选。

### 阶段 5C：批量、构建期微基准、LUT 压缩与近似路线（E4、E7、E8、E9）

- **E4 跨样本批量（1000 树、100 特征、500 样本）**：
  - depth=6 单样本 p50/p99：soa 5400/12763、跨样本 AVX2 8 通道（xs）5520/11832 ns/sample；批量 1/16/100/500 的 ns/sample：soa 5216.5/5358.7/5149.3/5216.3，xs 4436.1/966.1/1127.7/993.2。
  - depth=10 单样本 p50/p99：soa 13054/30667、xs 7794/17423；批量 soa 14538.4/13027.7/13282.9/13320.3，xs 8788.8/2304.5/2664.6/2443.7；max_abs_diff=0；rodata d6 571,172/304,032 B、d10 9,211,172/4,176,032 B。
  - 批量 ≥16 时 xs 吞吐快约 4.6~5.7 倍（depth 6 4.6~5.4、depth 10 5.0~5.7）；单样本延迟与 SoA 接近或更低。
  - **E4 16 通道 AVX-512 补测（AWS Ice Lake，1000 树、100 特征、500 样本合成模型）**：同一 Xeon Platinum 8375C（2 vCPU 同一物理核）上用 `g++ -O3 -march=native` 原生编译，`taskset -c 0`，depth 6/10 各 3 次独立重复中位数；objdump 确认 xs8 仅 `%ymm`（d6 38 条、d10 65 条）、xs16 仅 `%zmm`（d6 38 条、d10 62 条），两方法相对 soa 最大绝对差均为 0。depth 6 单样本 p50（ns/sample）：soa 7,436 / xs8 4,817 / xs16 4,772；批量 1/16/100/500（ns/sample）：soa 7,576/7,536/7,517/7,529，xs8 4,563/785/902/779，xs16 4,527/842/980/863；xs16/xs8 延迟比 0.99/1.07/1.09/1.11（批量 ≥16 时 xs16 慢 7%~11%，depth 6 下 16 样本通道未更快）。depth 10 单样本 p50：soa 29,896 / xs8 19,256 / xs16 18,989；批量：soa 24,236/23,438/23,544/23,290，xs8 14,515/2,925/3,209/2,527，xs16 14,220/1,898/2,264/1,774；xs16/xs8 延迟比 0.98/0.65/0.71/0.70（depth 10 且批量 ≥16 时 16 样本通道比 8 样本通道快 1.42~1.54 倍）。因此 16 通道跨样本路径只在较深模型批量场景有收益，depth 6 不启用；跨样本 8/16 通道已产品化为显式 `method="cross_sample_simd"`（`predict_batch_cols` 列主序批量接口，AVX2 8 通道，显式 `target_isa="avx512"` 16 通道），不进入单样本口径的 `auto`。
- **E7 构建期微基准替代静态 auto**：96 配置网格静态 auto regret（选中耗时/最优耗时）min 1.0 / p50 1.645 / p95 2.758 / max 3.253，49/96 超 1.5；最坏 T=100 D=4 nl=31 F=200（auto=soa 2621.6 vs branch_free 805.9）。接入 `auto_bench.py` 后真实模型：LightGBM_31/63/127=oblivious_hybrid，regret 1.0/1.0/1.006；CatBoost=oblivious_simd，1.0；XGBoost 由静态 oblivious_simd 7.976 改 branch_free（regret 9.043→1.0）。合成 16 配置子集在构建期微基准代理引擎 max regret 2.818，因 auto_bench 测生产生成器而网格用简化代理引擎，口径不同，不作为生产失败。新增 `oblivious_hybrid` 候选与测试。
- **E8 LUT 压缩与部分对称化**：
  - CatBoost（k_hist `{6:500}`、entries 32,000、不同叶值 8,926）：dense p50/p99 4.028/11.380、err 2.786e-6、rodata 150,016 B；packed 4.568/11.702、90,592 B；twolevel 3.828/8.878、149,824 B；partial_j2/3/4 12.884/10.400/7.292、err 9.949e-6、rodata 267,584/271,552/275,552 B。
  - LightGBM_31（437 树、k 1~30、LUT 310 树）：dense 1.648/2.003/1.263e-6/69,576 B、packed 1.777/2.326/22,536 B、twolevel 2.068/2.458/27,688 B；LightGBM_63 真实重塑（min_child_samples=5、373 树、k 1~62、LUT 267 树、entries 13,474、不同叶值 702）：dense 1.086/1.727/1.302e-6/56,384 B、packed 1.161/1.876/18,432 B、twolevel 2.176/2.551/21,024 B；LightGBM partial 无 top-j uniform 树 unavailable。
  - **可行键数与完美哈希边界（修正旧“2^k 个 mask 都是键”表述）**：对每棵树枚举 k 个唯一 `(feature, threshold)` 后，若同一特征在树中出现多个阈值，部分 mask 因要求 `v > th_hi` 且 `v <= th_lo`（`th_hi >= th_lo`）而不可达。按此精确定义统计（`.var/round5/e8_chd_keys.json`）：CatBoost 500 树 k=6：dense 32,000 键、feasible 26,834（比例 0.8386，仅省 16.1%），叶数 32,000；CHD 下界（4 B 值 + 4 B 桶元数据）214,672 B 已大于不含元数据的 dense 值表 128,000 B，PTHash 下界（4 B 值 + 1 B pilot/桶、负载 2.0）120,753 B 仅比 dense 值区少约 5.7%，且需额外哈希/位移间接查表，不能优于已实测的 packed（90,592 B，p50 4.568）与 twolevel（149,824 B，p50 3.828）。XGBoost 深度 6 全部 500 树（k=1~33）：dense 130,143,785,024 键、feasible 410,015,040（比例 0.0032），叶数 11,633 → feasible/叶 35,245.9x；k≤20 子集 219 树：46,960,704 / 8,000,064（0.1704），叶数 3,952 → 2,024.3x。LightGBM 深度 6 全部 500 树（k=7~23）：147,598,464 / 32,960,304（0.2233），叶数 8,912 → 3,698.4x；k≤12 子集 20 树：60,544 / 30,944（0.5111），叶数 246 → 125.8x。legacy LightGBM_31 / LightGBM_63 的 k≤12 子集 feasible/叶分别为 12.3x / 11.0x。结论：可行键数确实可少于 2^k，但非对称树仍为指数级且远大于叶数 L，CHD/PTHash 不能降到 O(L)；对称树 CatBoost 仅省 16.1% 且元数据/间接查表抵消收益。未继续实现 CHD/PTHash 原型，因为键数与内存下界及既有 packed/twolevel 实测已排除；分界仍为 k≤12 用稠密表、k>12 用 packed，仅 CatBoost 可顶部对称化，当前实现未把 packed/twolevel 纳入默认生成器。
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

5. 目标机原生产物 22/22 编译运行通过：SMT 开、关各 66 次运行（22 变体 ×3 次），全部 `n_gt_1e4=0`、`corr=1`，`max_abs_err` 与交叉编译产物一致（float32 9.54e-07~1.14e-05，double 8.44e-08）；原生 `.rodata` 与交叉 ICE 产物差 ≤136 B（相对 <0.11%，编译器生成常量与对齐差异），数据表规模一致。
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
3. 适用边界：需要 SIMD 目标（AVX2/AVX-512）+ float32；直接 `oblivious_simd_blend_regroup` 仍受跳过 padded 预算门禁约束（与 `oblivious_simd` 相同），混合 k 森林走 `oblivious_hybrid_blend_regroup`；标量 LUT、gather 路径与 `soa`/`soa_dedup`/`soa_dedup_blend` 不受益。非 SIMD 机器仍由 `auto` 选标量或遍历方法。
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
4. **不可用与 auto 护栏**：XGBoost/LightGBM 深度 6 的最大 k 分别为 33/23，超过 oblivious LUT 的 k≤20 限制，`oblivious_simd`、`oblivious_scalar`、`oblivious_simd_blend_regroup` 不可用；`oblivious_hybrid*` 可生成，但 XGBoost 仅 2/500 棵、LightGBM 仅 20/500 棵树进入 k≤12 的 LUT，其余遍历树主导延迟，整体慢于 SoA。旧填充率护栏（填充率≥0.5）使 XGBoost/LightGBM 深度 6 的 `auto` 不含 `soa`，旧配置最大遗憾 1.006 只适用于旧模型配置；现已改为 `max_depth≤8` 豁免填充率下限、按补齐后叶数组（500×2^6×4=128,000 B ≤ 256 KiB 预算）判断，深度 6 三模型 `auto` 均纳入 `soa`（E7 重跑详见阶段 7 自动选型节）。
5. 全部已测方法 `n_gt_1e4=0`；100 样本口径最大绝对误差 1.91e-6~7.80e-5，扩展统计见下方“重复区间、兄弟核条件与误差扩展”。三个模型同一轮基准中解析并校验树数与最大深度，结果 JSON `.var/bench/results-depth6-zen3.json` 存档（运行时不入库）。

表 24 与表 25 中两个 `blend_regroup` 方法的延迟与只读字节完全相同（Zen3 1.122/1.222、138,656 B；AWS 0.986/1.052 附近），原因是深度 6 CatBoost 全部树最大 k=6，`oblivious_simd_blend_regroup` 与 `oblivious_hybrid_blend_regroup` 生成同一份数据表与同一份循环代码，混合生成器仅多一层子命名空间包装（逐数组对比 `gfi`/`gth`/`glv` 全相等，仅 header 命名空间不同）。混合 k 森林中两条路径才分化，见阶段 7“混合 k 对照”。三个模型的 `soa` 只读字节同为 285,760 B 由补齐到 2^max_depth 决定，只与树数和最大深度有关，与填充率无关（CatBoost 100%、XGBoost 36.4%、LightGBM 27.9%）。XGBoost 的 `oblivious_hybrid` 与 `oblivious_hybrid_blend` 同为 38,112 B，因为混合 k 下 blend 只改变特征供给方式，不改变 LUT/树表结构。

#### 重复区间、兄弟核条件与误差扩展

两台机器的 lscpu 关键字段与测量期间兄弟核忙占比：本地 AMD EPYC 7543 128 线程，Thread(s) per core=2、Core(s) per socket=32、Socket(s)=2，表 24 各方法 3 次重复中兄弟核忙占比中位 0~0.101；AWS Xeon Platinum 8375C 2 vCPU，Thread(s) per core=2、Core(s) per socket=1、Socket(s)=1，表 25 兄弟核忙占比 ≤0.027（测量方法沿用 E5 的兄弟核探针）。两张表每格 3 次重复的 min/max 区间（ns/tree）：

| 模型 | 方法 | Zen3 p50 中位 [min,max] | Zen3 p99 中位 [min,max] | AWS p50 中位 [min,max] | AWS p99 中位 [min,max] |
|------|------|-------------------------|-------------------------|------------------------|------------------------|
| CatBoost | branch_free | 8.356 [8.276,8.776] | 14.486 [14.166,14.708] | 6.224 [6.196,6.224] | 12.572 [12.534,12.884] |
| CatBoost | soa | 5.09 [5.01,5.13] | 5.632 [5.19,6.032] | 6.712 [6.712,6.732] | 6.85 [6.846,7.016] |
| CatBoost | soa_dedup | 2.546 [2.546,2.546] | 2.704 [2.684,2.926] | 3.208 [3.194,3.21] | 3.27 [3.26,3.278] |
| CatBoost | soa_dedup_blend | 2.384 [2.384,2.386] | 2.504 [2.504,2.784] | 2.15 [2.146,2.21] | 2.236 [2.188,2.256] |
| CatBoost | oblivious_simd | 3.146 [3.146,3.146] | 3.326 [3.306,3.348] | 2.142 [2.142,2.144] | 2.174 [2.17,2.174] |
| CatBoost | oblivious_scalar | 3.126 [3.124,3.126] | 3.266 [3.266,3.286] | 3.198 [3.196,3.198] | 3.214 [3.212,3.216] |
| CatBoost | oblivious_hybrid | 3.164 [3.146,3.166] | 3.326 [3.306,3.346] | 2.146 [2.144,2.148] | 2.178 [2.172,2.18] |
| CatBoost | oblivious_hybrid_blend | 1.482 [1.482,1.484] | 1.584 [1.582,1.602] | 1.244 [1.242,1.256] | 1.254 [1.254,1.272] |
| CatBoost | oblivious_simd_blend_regroup | 1.122 [1.122,1.122] | 1.222 [1.202,1.242] | 0.982 [0.98,0.984] | 1.044 [1.036,1.048] |
| CatBoost | oblivious_hybrid_blend_regroup | 1.122 [1.122,1.142] | 1.222 [1.202,1.242] | 0.986 [0.986,0.992] | 1.052 [1.05,1.056] |
| XGBoost | branch_free | 8.016 [7.974,8.496] | 18.554 [18.454,19.758] | 5.352 [5.35,5.37] | 15.42 [15.35,15.494] |
| XGBoost | soa | 5.15 [5.13,5.15] | 5.95 [5.85,6.052] | 6.658 [6.658,6.662] | 6.904 [6.852,6.92] |
| XGBoost | soa_dedup | 6.914 [6.912,6.932] | 7.074 [7.072,7.614] | 8.612 [8.586,8.618] | 8.936 [8.886,12.334] |
| XGBoost | soa_dedup_blend | 6.614 [6.612,6.654] | 6.774 [6.754,6.892] | 8.354 [8.348,8.4] | 8.704 [8.678,8.736] |
| XGBoost | oblivious_hybrid | 8.316 [8.254,8.336] | 19.476 [19.416,19.538] | 5.26 [5.242,5.262] | 15.346 [15.228,15.396] |
| XGBoost | oblivious_hybrid_blend | 8.076 [8.034,8.176] | 19.136 [18.876,19.256] | 5.248 [5.24,5.264] | 15.362 [15.27,15.396] |
| XGBoost | oblivious_hybrid_blend_regroup | 8.096 [8.094,8.376] | 19.036 [18.994,19.476] | 5.254 [5.24,5.26] | 15.314 [15.31,15.388] |
| LightGBM | branch_free | 14.546 [14.526,14.588] | 19.236 [19.116,21.54] | 14.564 [14.47,14.574] | 20.462 [20.432,20.866] |
| LightGBM | soa | 5.11 [5.09,5.15] | 6.212 [5.29,8.756] | 6.754 [6.748,6.768] | 6.978 [6.958,6.99] |
| LightGBM | soa_dedup | 6.814 [6.812,6.832] | 6.972 [6.954,7.014] | 8.69 [8.686,8.764] | 9.014 [8.994,9.096] |
| LightGBM | soa_dedup_blend | 6.552 [6.552,6.692] | 6.914 [6.714,7.596] | 8.35 [8.34,8.378] | 8.76 [8.712,8.812] |
| LightGBM | oblivious_hybrid | 13.606 [13.586,13.726] | 18.596 [18.414,18.636] | 14.214 [14.172,14.246] | 19.498 [19.342,19.706] |
| LightGBM | oblivious_hybrid_blend | 13.986 [13.926,14.006] | 18.596 [18.556,19.698] | 14.228 [14.228,14.39] | 19.594 [19.378,19.776] |
| LightGBM | oblivious_hybrid_blend_regroup | 13.624 [13.586,13.666] | 18.134 [17.994,20.618] | 14.294 [14.228,14.426] | 19.612 [19.388,21.062] |

区间重叠、差异小于区间的 p50 对（表中标注为不可区分）：Zen3 上 CatBoost `oblivious_simd_blend_regroup` 与 `oblivious_hybrid_blend_regroup` 同为 1.122；`oblivious_simd` 与 `oblivious_hybrid` 区间重叠（3.146 对 3.164）；XGBoost `branch_free`（8.016 [7.974,8.496]）与 `oblivious_hybrid`（8.316）、`oblivious_hybrid_blend`（8.076）、`oblivious_hybrid_blend_regroup`（8.096）区间两两重叠，三个 hybrid 变体彼此区间也重叠；LightGBM `oblivious_hybrid`（13.606）、`oblivious_hybrid_blend`（13.986）与 `oblivious_hybrid_blend_regroup`（13.624）区间重叠。AWS 上 XGBoost `branch_free` 与三个 hybrid 变体、LightGBM 三个 hybrid 变体区间均重叠；`blend_regroup` 与 `hybrid_blend_regroup` 在 CatBoost 上差异（0.004）小于区间。

兄弟核空闲条件重测（Zen3，每配置 9 次运行即 3 次调用 × 3 次重复，忙占比 ≤0.101；AWS 表 25 本身即忙占比 ≤0.027 的空闲口径）：

| 模型 | 方法 | 原表 p99（忙） | 空闲重测 p99 中位 [min,max] | 空闲重测 p50 |
|------|------|----------------|-----------------------------|--------------|
| CatBoost | oblivious_simd_blend_regroup | 1.222 | 1.242 [1.222,1.244] | 1.122 |
| CatBoost | oblivious_hybrid_blend_regroup | 1.222 | 1.262 [1.222,2.184] | 1.122 |
| CatBoost | soa | 5.632 | 5.310 [5.250,5.390] | 5.130 |
| CatBoost | oblivious_scalar | 3.266 | 3.266 [3.266,5.570] | 3.126 |
| XGBoost | branch_free | 18.554 | 18.776 [18.714,18.856] | 8.036 |
| XGBoost | soa | 5.950 | 6.112 [5.890,7.976] | 5.150 |
| XGBoost | oblivious_hybrid_blend_regroup | 19.036 | 19.036 [18.976,19.136] | 8.134 |
| LightGBM | branch_free | 19.236 | 18.796 [18.654,21.800] | 13.946 |
| LightGBM | soa | 6.212 | 5.350 [5.290,7.174] | 5.110 |
| LightGBM | oblivious_hybrid | 18.596 | 20.518 [19.658,20.980] | 13.866 |
| LightGBM | oblivious_hybrid_blend_regroup | 18.134 | 20.138 [19.276,21.058] | 14.046 |

AWS 表 25 空闲口径 p99：CatBoost `oblivious_simd_blend_regroup` 1.044、`oblivious_hybrid_blend_regroup` 1.052、`soa` 6.850；XGBoost `soa` 6.904、`branch_free` 15.420、`oblivious_hybrid_blend_regroup` 15.314；LightGBM `soa` 6.978、`branch_free` 20.462、`oblivious_hybrid_blend_regroup` 19.612。两表 p99 均在新口径下重测，原表与空闲口径差异在调度抖动范围内，但跨机比较仍只能同机同口径。

误差统计从 100 个样本扩展到全部 569 个 breast_cancer 样本与 10,000 个生成压力样本（报告 max / 99.9 分位）：本地 569 样本总体 max 8.73e-5（LightGBM `soa`/`soa_dedup`/`soa_dedup_blend` 三者同值）、99.9 分位 8.33e-5；10,000 压力样本总体 max 8.50e-5、99.9 分位 7.61e-5；AWS 569 样本总体 max 8.73e-5、99.9 分位 8.03e-5，10,000 压力样本 max 8.50e-5。全部 `n_gt_1e4=0`，最坏值距 1e-4 门限 1.15 倍余量。逐方法误差明细在 `.var/round5/sibling_lscpu_error.json` 的 `error_stats_local`/`error_stats_aws`（运行时不入库）。

#### 混合 k 对照（depth 4 与 depth 6 各 250 棵）

为验证 hybrid 路径真正起作用的区间，构造 500 棵树中 250 棵 k=4、250 棵 k=6 的 CatBoost 混合森林（同一 breast_cancer 划分，独立 ctypes 569 样本误差口径），两条 `blend_regroup` 路径才分化：

| 方法 | p50 中位 [min,max] | p99 中位 [min,max] | 只读字节 (B) | 569 样本最大误差 |
|------|--------------------|--------------------|--------------|------------------|
| `oblivious_simd_blend_regroup`（补齐到 k=6） | 1.404 [1.404,1.404] | 1.524 [1.522,2.506] | 141,636 | 9.03e-06 |
| `oblivious_hybrid_blend_regroup`（按 k 分组不补齐） | 1.262 [1.262,1.262] | 1.624 [1.524,2.506] | 92,300 | 5.97e-06 |
| `oblivious_hybrid_blend` | 1.584 [1.584,1.584] | 1.702 [1.702,1.702] | 92,112 | 6.49e-06 |
| `oblivious_hybrid` | 2.706 [2.706,2.706] | 2.846 [2.846,2.846] | 99,904 | 6.49e-06 |

混合 k 时 `oblivious_hybrid_blend_regroup` 按 k 分组，不把小 k 树补齐到最大 k（本例只读字节少 34.8%），且 k=4 组层数更短，p50 快 1.404→1.262；全部树同 k（如 depth 6 CatBoost）时两者生成等价数据表，仅 `hybrid` 多一层子命名空间包装（`gfi`/`gth`/`glv` 数组逐项相等）。因此 hybrid 路径在「森林内同时存在多种 k」或「小 k 树也会被补齐到 max k 导致 padded 字节超预算」时起作用；同 k 森林用 `oblivious_simd_blend_regroup` 即可。

#### 其他已排除方向与消融结论

- **消融与指令计数（E 后续，CatBoost 500 树 `oblivious_simd_blend_regroup` 基线 1.122/1.582）**：索引换常数 0.620/0.702（p50 降 44.7%，未达 50% 阈值）；LUT 值换常数但保留 gather 1.062/1.644（旧标量基线降 39.7%；后续 gather 成本消融与向量叶累加基线重测证明其高于 1.002 基线，布局方向停止，见 round7）；特征向量换常数 0.760/1.002（降 32.3%，达到 ≥30% 阈值，说明扩大树组或减少 distinct 特征有方向价值）；去掉 gather 改常量累加 0.640/0.680；只读字节与常量累加 11,684 B。以 `objdump -d --no-show-raw-insn` 重测基线对象共 4,140 条（向量 3,141 / 非向量 999），旧 5,678/2,537 来自 raw-byte 误计数已纠正；999 条非向量构成：主路径 906（`movslq` 463、`add` 348、`sub` 58、`mov` 28、`movabs` 6、`shl` 2、`xor` 1）、前置 20（`push` 6、`mov` 4、`lea` 2、`add` 2、`and/sub/xor/xchg/cmp/jne` 各 1）、收尾 73（`or` 16、`seta` 13、`xor` 12、`shl` 7、`pop` 6、`add` 4、`cltq` 4、`mov/lea/sub` 各 2、`movslq/jne/ret/call/data16` 各 1）；四条约束下无单一占比 ≥50% 的瓶颈，主因是索引链与特征供给共同构成。
- **LUT gather 三变体**：`vgatherdps` 1.222/1.364、8 标量 load + insert 1.222/1.622、4 `vinsertps` + 4 load 1.162/1.302，三者 p50 均高于现状 1.122，且误差 3.27e-6 与现状 3.99e-6 不同（求和顺序/指令差异），不接入；objdump 分别 `vgather=62`、`vinsertps=248`、`vinsertps=372/vmovss=505`。
- **索引链优化**：当前 blend 每层循环已把索引累加保持在向量域（`vpor`/`vpand`，objdump 无 `vmovmskps` 标量移位）。方案一「向量域索引累加 + 阈值向量预载」实测 p50 1.122、p99 1.484，无收益；方案二「两层合并索引」p50 1.082 但 p99 2.244 退化，不接入。组间交错 `interleave2` p50 1.122/p99 1.624 无收益。
- **16/32 树组静态统计**：16 树组 mean d=3.946、p50=4、p90=7、max=11，per-tree blend 次数 1.096（8 树组 1.084）；32 树组 mean d=6.467、p50=6、p90=12、max=15，per-tree blend 0.984。判据 d_16 明显低于 3.3 且 p50 低于 1.122 才接入，实测 d_16 高于阈值、未实现。
- **相同结构树对与死层**：breast_cancer 全部 569 行、float32 特征/阈值、特征值域有界前提下，六层 `(feature, threshold)` 完全相同的树对为 5,758/124,750=4.62%（最大类 103 棵、贡献 5,253 对），低于 10% 判据；某层阈值落在特征取值域外、所有样本走同一侧的死层为 0/3,000=0%。统计所用样本范围与前提已写明，不实现折叠。
- **定点量化**：Q24 全 569 样本决策翻转 1/1,707,000（5.86e-7），且 Q24 值域在 int32 溢出值 63,277 个；Q16 round 翻转 202/1,707,000、trunc 189；100 测试样本 Q24 1/300,000、Q16 24/26。翻转非 0，不实现。
- **叶值压缩 + 每树 64 位掩码 popcount rank**：XGBoost 叶值数组可约 128,000→46,000 B，但 SoA 总只读 285,760 B 已在 L2 内，映射仍为 O(2^d)，popcount 开销可能抵消；只在只读数据段有硬预算时实现，当前不实现、不改变延迟现状（也不劣于现状 3%）。
- **阈值编号化（SoA 节点 5 B→2 B）**：每层建全局 `(feature, threshold)` 条件表，节点改为 uint16 条件号（层内条件号去重）。CatBoost/XGBoost/LightGBM 三模型节点表 500×63×2=63,000 B，加上条件表后 `.rodata` 分别 285,760→195,872 / 196,720 / 209,056 B（降 31.5% / 31.2% / 26.8%，条件表分别为 4,420 / 5,220 / 17,620 B）。Zen3、g++ 13.3.0、`-O3 -march=native -mavx2`、空闲核 CPU58（兄弟核 busy 中位 ≤0.076）、3 次调用×每次 3 runs 中位数实测 p50/p99：CatBoost soa 5.030/5.972 → thnum 6.172/6.952，XGBoost 5.170/6.992 → 6.192/8.436，LightGBM 5.130/5.350 → 6.252/6.412，p50 升 19.8%~22.7%；误差与 soa 逐项一致（9.95e-6 / 1.91e-6 / 7.80e-5，`n_gt_1e4=0`）。原预测「数据降到约 150 KB、延迟约 2.7 ns/tree」未成立（实际只读 195,872~209,056 B、6.172~6.252 ns/tree），说明压缩只读字节未触及主要瓶颈，瓶颈在每层依赖链与条件号间接寻址；CatBoost 对称层去重对照 S9 dedup 2.524/2.684 ns/tree、143,308 B 更小更快，故节点编号压缩不纳入生成器。
- **标量目标深度 6 实测**（`-O3 -march=x86-64 -mno-avx -mno-avx2`，3 次重复中位数）：CatBoost `auto` 选 `oblivious_scalar`（3.308/5.890，ro 152,000 B，err 9.949e-6），`branch_free` 8.856/15.030；XGBoost `auto` 选 `oblivious_hybrid`（8.214/19.876，38,032 B，5.722e-5），`branch_free` 8.274/20.018；LightGBM `auto` 选 `oblivious_hybrid`（14.186/19.616，278,120 B，9.898e-6），`branch_free` 15.710/22.282。Scalar 列见选用建议表。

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

深度 6 方法选用建议（先查 `analyze_auto_selection` 输出的四个量：填充率、对称度、`d1_share`、最大 k）：

| 情况 | 先查的量 | 选什么 | 依据与代价 |
|------|----------|--------|------------|
| 能在目标机跑构建期微基准（默认） | — | `auto` | 旧配置最大遗憾 1.006；深度 6 在旧填充率护栏下遗憾 1.56/2.66，修改护栏后 E7 重跑为 CatBoost 1.000、XGBoost 0.996、LightGBM 1.000 |
| 对称树、最大 k≤20、填充率接近 1、float32+AVX2 | 填充率、最大 k、对称度 | `oblivious_simd_blend_regroup`；k 混合用 `oblivious_hybrid_blend_regroup` | Zen3 1.122/1.222、Ice Lake 0.986/1.052；只读 138,656 B；`oblivious_hybrid_blend` 慢 1.32x，`soa_dedup_blend` 慢 2.1x |
| 非对称树、最大深度≤8、填充率<0.5、float32+AVX2 | 填充率、最大深度 | `auto`（改护栏后候选含 `soa`，目标机微基准选最快）；最大深度>8 且填充率<0.5 时须显式传 `method="soa"` | XGBoost Zen3 5.150/5.950、LightGBM 5.110/6.212；旧护栏下未选 `soa` 代价 1.56 与 2.66 倍，改护栏后消除 |
| 非对称树、填充率≥0.5、最大深度≤12 | 填充率、`d1_share`、对称度 | `auto`（候选含 `soa` 与去重方法） | 表 17 判据与表 24 实测 |
| 需要 SoA 兼容路径且树高度对称 | `d1_share`、对称度、填充率 | `soa_dedup_blend` | CatBoost Zen3 2.384/2.504、AWS 2.150/2.236，仍慢于 `blend_regroup` 约 2.1 倍；XGBoost/LightGBM 上 `soa_dedup*` 慢于 `soa` |
| 误差要求严于 1e-5 | 误差门限 | 任意方法加 `accum_double=True` | 误差 8.444e-8，延迟增加 5%~10% |
| 标量目标（无 AVX2） | `target_isa` | `auto`：CatBoost 选 `oblivious_scalar`，XGBoost/LightGBM 选 `oblivious_hybrid` | CatBoost `oblivious_scalar` 3.308/5.890（`branch_free` 8.856/15.030）；XGBoost `oblivious_hybrid` 8.214/19.876（`branch_free` 8.274/20.018）；LightGBM `oblivious_hybrid` 14.186/19.616（`branch_free` 15.710/22.282）；XGBoost/LightGBM 最大 k>20 无 `oblivious_scalar` |
| 只读体积或 I-cache 受限 | 体积预算 | `branch_free` | CatBoost 36,508 B、XGBoost 21,396 B、LightGBM 35,332 B；延迟非最低（CatBoost 为最快 7.45x，LightGBM 为 `soa` 2.85x）；无 LUT 且任意深度可用 |
| p99 尾延迟敏感或需跨 CPU 稳定 | 尾延迟要求 | `soa`；CatBoost 选 `oblivious_simd_blend_regroup` | XGBoost p99 Zen3 5.950、AWS 6.904；LightGBM p99 Zen3 6.212、AWS 6.978；CatBoost 最快方法 p99 1.222/1.044 最低 |
| 仅追 p50 且目标为 Ice Lake（XGBoost） | 目标 CPU | `oblivious_hybrid_blend`（AWS 5.248 略快于 `soa` 6.658） | p99 15.362 高于 `soa` 6.904；Zen3 上 `soa` 5.150 明显更快，跨 CPU 稳定选 `soa` |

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

#### 16 树组 ymm（AVX-512VL）vs ymm8 vs zmm16 同机对照

为区分「16 树组无效」与「512 位操作有额外代价」，在同一 AWS Ice Lake 主机用 256 位 ymm（AVX-512VL）实现 16 树组 `blend_regroup`，与 ymm 8 通道、zmm 16 通道同机对照（每配置 9 次运行 p50/p99，ns/tree；全部 `n_gt_1e4=0`）：

| 模型 | 方法 | ymm8 8 树组 | ymm16 16 树组 | zmm16 16 通道 | 只读字节 (B) | 误差 ymm8/ymm16/zmm16 |
|------|------|-------------|---------------|---------------|--------------|------------------------|
| CatBoost | `blend_regroup` | 0.986/1.054 | 0.998/1.066 | 1.140/1.202 | 138,680 附近 | 3.99e-6 / 4.65e-6 / 2.51e-6 |
| XGBoost | `oblivious_hybrid_blend_regroup` | 5.258/15.384 | 5.258/15.284 | 5.266/15.242 | 38,112 | 5.72e-5 / 5.72e-5 / 5.72e-5 |
| LightGBM | `oblivious_hybrid_blend_regroup` | 14.320/19.824 | 14.370/20.060 | 14.408/20.154 | 277,888 | 9.90e-6 / 9.90e-6 / 9.90e-6 |

判读：ymm16 未快于 ymm8（CatBoost 0.998 对 0.986，p50 区间 0.996~0.998 对 0.982~0.992），三种宽度基本持平或 zmm16 更慢；16 树组本身不带来收益，瓶颈在每树工作量与索引链而非 lane 宽度。`auto` 在 AVX-512 机器上仍选 8 通道 ymm，不启用 16 树组。本地 `lscpu` 与 AWS `lscpu` 关键字段见“重复区间、兄弟核条件与误差扩展”。

#### 深度 6 指令级与分组/布局后续实验（round6）

基准为 CatBoost 500 树 depth=6 `oblivious_simd_blend_regroup`（Zen3，空闲物理核 CPU52/56，g++ 13.3.0，`-O3 -march=native -mavx2 -fno-omit-frame-pointer`，每变体 3 次独立重复取中位数；误差为 569 样本最大绝对误差与 `n_gt_1e4`）。

**基线指令与 vaddss 依赖结构**：基线 p50/p99 1.122/1.222、误差 3.992e-6、`n_gt_1e4=0`；对象 4,140 条（向量 3,141 / 非向量 999，栈操作数 804）。999 条非向量在主路径 906、前置 20、收尾 73（分类见上节）；标量指令走整数端口，与向量端口独立。500 条 `vaddss` 的目的寄存器为 `%xmm13:118、%xmm14:86、%xmm12:78、%xmm11:46、%xmm10:36、%xmm9:29、%xmm8:29、%xmm7:28、%xmm3:14` 等，分布在多个部分和/目的地寄存器，不是单累加器 500 步串行依赖链；因此拆更多标量部分和不构成收益来源（实测反而变慢）。

**向量叶累加（已产品化）**：float32 + SIMD 且 `accum_double=False` 时，`oblivious_simd*`/`oblivious_hybrid*` 的 gather/blend/blend_regroup 路径改为每树组一次向量叶值 gather（AVX2 `_mm256_i32gather_ps` / AVX-512 `_mm512_i32gather_ps`）+ `_mm256_add_ps`/`_mm512_add_ps` 累加，末尾一次水平求和（AVX2 `_mm_hadd_ps` / AVX-512 `_mm512_reduce_add_ps`）；`accum_double=True` 与 `float_type="double"` 保持标量累加。产品化后 CatBoost 500 树 depth=6 三次重复 p50 1.002/1.002/1.002、p99 1.122、误差 1.353e-6、`n_gt_1e4=0`，对象指令 2,447 条（向量 2,357 / 非向量 90，`vgatherdps` 62、`vaddps` 63、`vaddss` 5）；gather/blend/blend_regroup 三路径均有生成代码数值精确性单测。

| 变体 | p50 中位 (ns/tree) | p99 中位 | 最大绝对误差 | 总指令 | 向量/非向量 | 判读 |
|------|--------------------|----------|--------------|--------|-------------|------|
| 基线（标量叶累加） | 1.122 | 1.222 | 3.992e-6 | 4,140 | 3,141/999 | 基线 |
| `acc_vec_gather1` | 1.002 | 1.122 | 1.353e-6 | 2,447 | 2,357/90 | 满足判据，已产品化 |
| `acc_vec_gather4` | 1.002 | 1.122 | 1.131e-6 | 2,474 | 2,384/90 | 与 1 累加器持平，无额外收益 |
| `acc_vec_insert1/4` | 1.202/1.242 | 1.302/1.342 | 1.353e-6/1.131e-6 | 4,334/4,384 | 3,314/1,020、3,360/1,024 | 标量 insert 供给劣于基线 |
| `acc_scalar_partial2/4` | 1.182/1.282 | 1.302/1.384 | 2.867e-6/3.230e-6 | 4,345/4,704 | 3,330/1,015、3,685/1,019 | 标量部分和劣于基线 |
| `acc_scalar_lane8` | 1.242 | 1.344 | 1.694e-6 | 4,586 | 3,603/983 | 劣于基线 |
| `reg_direct_bcast` | 1.062 | 1.162 | 3.992e-6 | 4,258 | 3,263/995 | 非向量 -4、p50<1.122，单独达标 |
| `acc_gather_direct1/4` | 1.002/1.002 | 1.122/1.122 | 1.353e-6/1.131e-6 | 2,557/2,598 | 2,456/101、2,497/101 | 叠加 direct broadcast 无额外 p50 收益 |

**寄存器预算与按层直接广播**：`reg_direct_bcast` 把每层特征向量改为现场 `vbroadcastss`（`vbroadcastss` 14→43），不再预先把 30 个特征×8 lane 写入栈（栈操作数 804→704），objdump 显示 `%ymm0`~`%ymm15` 共 16 个 ymm 全部被使用：

| 资源 | 预算 | 实测与说明 |
|------|------|------------|
| 累加器、索引、常量 | 累加器 1、索引 1、掩码/零常量 1~2 | 索引与累加跨层全程占用，16 ymm 无空闲 |
| 每层特征向量 | 每层 1~2 个（重分组后 mean d≈2.3，单层当场生成，用完释放） | 只驻留当前层；整组 6 层×d 个特征向量放不下 |
| 比较/阈值/gather 临时 | 阈值 1、比较掩码 1、临时 1~2 | 固定处于比较与位掩码路径 |
| 结论 | 按层重排可让每层 1~2 特征向量寄存器化 | 非向量降至 995（-4）且 p50 1.062<1.122；与向量叶累加组合 p50 同为 1.002，无额外收益，不接入生成器 |

**分组顺序局部搜索/ILS**：在保持 8 树组下用局部搜索/ILS 优化分组顺序，CatBoost depth=6 的 mean d 由 2.457 降至 2.320（per-tree blend 1.084→0.990，blend 操作 542→491），但未达判据 mean d<2.0；p50 1.062/p99 1.342（误差 1.967e-6）。贪心重分组已接近该规模局部最优，停止该方向。早期 `group_ils` 误差 11.897 来自重排映射缺陷，已修正后取 `group_ils_fixed` 数据。

**LUT 跨树交织布局与 gather 成本判别**：按索引跨树交织（同一索引 8 树叶值连续）全量变体 p50 1.162/p99 1.222（慢于基线 1.122），误差 3.992e-6 不变，指令 4,256（向量 3,185 / 非向量 1,071，栈 867）。交织前后去掉叶查找消融：

| 变体 | p50 (ns/tree) | 总指令 | 说明 |
|------|---------------|--------|------|
| 基线去掉叶查找 | 0.640 | 2,135 | 常量累加，无 gather |
| 基线保留 gather | 1.062 | 2,671 | 原布局 gather |
| 交织去掉叶查找 | 0.640 | 2,135 | 常量累加，无 gather |
| 交织保留 gather | 1.002 | 2,733 | 跨树交织 gather |

gather 边际成本由基线 1.062−0.640=0.422 降至交织后 1.002−0.640=0.362，仅降 14.2%，86% 仍留存；全量交织变体还因地址偏移计算变慢（1.162）。说明 gather 成本主要来自 gather 微码与端口占用而非缓存行数，LUT 布局方向停止，接受现有 `vgatherdps` 形式。

**跨样本 16 样本通道深度拐点（BLOCKED）**：depth 6 与 depth 10 两端已有 AWS Ice Lake 数据，depth 8/12 中间点需同一 AVX-512 机器补测；AWS 实例 `ubuntu@3.115.14.3` 已关机且本机无 aws CLI/控制凭据，本地 Zen3 无 AVX-512。本地已对生成的 depth 8/12 跨样本 16 通道头文件做语法/指令集编译校验（`g++ -std=c++17 -O3 -mavx512f -mavx512vl`）：两份头文件均编译通过且目标对象各含 12 处 `zmm` 指令；性能未测，当前「depth≥10 且批量≥16」建议为暂定，待补测 depth 8/12 后按拐点更新。

#### 深度 6 `soa` 向量叶累加（round7）

`soa` 生产实现为 `SoaNoPadGenerator`（`method="soa"`），round7 把 float32 且 `accum_double=False` 的叶值累加改为向量形式：每 8 树组 `_mm256_load_si256` 读 `nodes`、减 `N_LEAVES-1` 得叶索引、加 lane 偏移 `i*N_LEAVES` 后一次 `_mm256_i32gather_ps` 取 8 个叶值并 `_mm256_add_ps` 累加到 `__m256 accv`，循环结束后水平求和加入 `sum`；尾部不足 8 树走标量。`accum_double=True` 与 `float_type="double"` 保持原标量循环，不改精度契约。

基准口径：Zen3（AMD EPYC 7543），g++ 13.3.0，`-std=c++17 -O3 -march=native -mavx2 -fno-omit-frame-pointer`，`taskset` 绑定空闲物理核（CPU52/56），每模型 3 次独立脚本重复、每次 3 次重复取中位数；误差为 100 样本最大绝对误差，全部 `n_gt_1e4=0`：

| 模型 | 方法 | p50 中位 (ns/tree) | p99 中位 (ns/tree) | 100 样本 max_abs_err | 总指令/向量/非向量 | `vaddss`→`addps` |
|------|------|--------------------|--------------------|----------------------|--------------------|------------------|
| XGBoost | 标量基线 | 5.148 | 6.712 | 1.91e-6 | 811/334/477 | 12→0 |
| XGBoost | 向量叶累加 | 4.848（-5.8%） | 5.510 | 7.25e-5 | 798/318/480 | 0→2 |
| LightGBM | 标量基线 | 5.330 | 6.712 | 7.80e-5 | 826/335/491 | 12→0 |
| LightGBM | 向量叶累加 | 4.890（-8.3%） | 5.930 | 1.62e-5 | 813/320/493 | 0→2 |
| CatBoost | 标量基线 | 5.030 | 5.370 | 9.95e-6 | 811/331/480 | 12→0 |
| CatBoost | 向量叶累加 | 4.808（-4.4%） | 5.090 | 1.79e-6 | 798/316/482 | 0→2 |

判读：

1. **p50 下降、误差在门限内**：三模型 p50 降 4.4%~8.3%；569 样本 `vec-vs-baseline` 最大绝对误差 XGBoost 7.63e-5（最大相对 3.26e-6）、LightGBM 1.72e-5（对 `model.predict(raw_score=True)` 基线 8.73e-5 更好）、CatBoost 1.24e-5，全部 `n_gt_1e4=0`。XGBoost 误差较基线 1.91e-6 上升来自 float32 求和顺序改变（8 通道向量累加后水平求和）。
2. **非向量指令未下降**：总计下降来自向量累加指令替换逐树标量 `vaddss`（12→0，新增 `addps` 2 条），但非向量指令三模型分别为 477→480、491→493、480→482（+3/+2/+2），尾部标量循环新增 `cltq` 14 条；因此评论中「同时降低非向量指令」的预期不成立，瓶颈在每层索引链而非叶累加。
3. **范围**：仅 `soa`（`SoaNoPadGenerator`）float32 路径；`soa_dedup`/`soa_dedup_blend` 与 `SoaGenerator` 不在本次范围，保持标量；AWS `soa` 列未做向量叶重测。

#### round7 指令缺口、消融重测、等价类合并、部分展开与 32 树组

基准对象均为 CatBoost 500 树 depth=6 `oblivious_simd_blend_regroup`（Zen3，g++ 13.3.0，`-std=c++17 -O3 -march=native -mavx2 -fno-omit-frame-pointer`，每配置 3 次独立重复取中位数）。round6 向量叶累加生产基线：p50/p99 1.002/1.122、最大绝对误差 1.353e-6、`n_gt_1e4=0`、对象指令 2,447（向量 2,357 / 非向量 90）、函数字节 18,699、只读字节 138,688。

**指令构成与 vcmp/vpand/vpor 缺口**：对象 2,447 条中向量 2,357、非向量 90。向量分类：load/store/move 766、bitwise 543、blend 538、compare 295、arithmetic 70、gather 62、index add 58、broadcast/permute 21、vector misc 4；最大单项助记符为 `vmovaps` 689，其后 `vblendvps` 538、`vpand` 285、`vcmpgtps` 281、`vpor` 258、`vaddps` 63、`vmovdqa` 62、`vgatherdps` 62、`vpaddd` 58、`vbroadcastss` 14。62 组×6 层共 372 个源组层，生成器对全部组层都生成比较/与/或，但 GCC 的公共子表达式消除（CSE）按生成后相同表达式合并：

| 助记符 | 源组层/操作 | 实测 | 合并规则 | 缺口来源 |
|--------|-------------|------|----------|----------|
| `vcmpgtps` | 372 层比较 + 1 `vcmpeqps` 全 1 掩码 | 281（+1 `vcmpeqps`） | 相同 8-lane (feature, threshold) 向量 CSE 为 1 次比较 | 91 层比较被复用 |
| `vpand` | 372 层按位与 | 285 | 按 (比较键, 层位) 唯一化；4 层复用同比较键但层位不同仍需各自掩码 | 87 层掩码被复用 |
| `vpor` | 372 层索引 OR | 258 | `0\|x` 折叠，跨组相同部分 OR 子表达式复用 | 114 个 OR 节点被折叠/复用 |
| `vpaddd` | 62 组 leaf 偏移加 | 58 | 相同完整索引的 offset 加 CSE | 4 个 offset 加被复用 |
| `vblendvps` | 538 个编译期不同 blend mask（542 次源 blend 中 4 组被 GCC 合并） | 538 | 生成器静态 mask blend | 与 542 源次数差 4 来自同组重复特征合并 |

结论：缺口全部来自编译期 CSE 与常量折叠，不存在「部分组层数少于 6」或「相邻层共用一次比较」的生成器规则；生成器对全部 62 组按 6 层生成。

**四消融新基线重测**：在向量叶累加基线 1.002 上重测（误差均按原 harness 100 样本，消融值常数后误差预期变大）：

| 消融 | p50 (ns/tree) | Δp50 vs 1.002 | 占比 | 指令数 | Δ指令 | 说明 |
|------|---------------|----------------|------|--------|-------|------|
| 基线（向量叶累加） | 1.002 | — | — | 2,447 | — | p99 1.122，err 1.353e-6 |
| 索引换常数 `abl_const_index` | 0.720 | −0.282 | −28.1% | 486 | −1,961 | 去掉特征/阈值比较与索引链，保留 gather + `addps` |
| 特征向量换常数 `abl_const_features` | 0.800 | −0.202 | −20.2% | 1,890 | −557 | 保留比较/索引链 + gather + `addps`，特征向量常数 |
| LUT 值换常数保留 gather `abl_lut_const_keep_gather` | 1.062 | +0.060 | +6.0% | 2,671 | +224 | 保留索引链与 gather，叶子结果不累加；该消融未复用基线 CSE 组块，指令与 p50 均高于基线 |
| 去掉 gather 改常量累加 `abl_no_gather_const` | 0.640 | −0.362 | −36.1% | 2,135 | −312 | 保留索引链，去掉 gather 与向量累加 |

新基线下差值最大的单项是叶值 gather + 向量累加链（去掉后 Δ−0.362，占 1.002 的 36.1%），其后为索引链 28.1%、特征供给 20.2%；旧标量叶累加基线下索引链占比更高，是因为向量叶累加同时消去了标量累加开销。

**等价类重算与 `merge_identical` 生产化**：按六层 `(float_feature_index, float32 threshold)` 完全相同划分等价类，500 棵树得到 281 个等价类（非单例 34 类、单例 247 类），最大类 103 棵；类大小直方图：1×247、2×17、3×4、5×3、6×3、8×1、11×1、12×3、16×1、103×1。可省树数 219（43.8% ≥ 5% 判据），相同树对 5,758/124,750=4.62%（其中最大类贡献 C(103,2)=5,253 对），非单例类中叶值表逐项相同的类为 0。合并前后预测仅改变 float32 求和顺序，数学等价。已将 `merge_identical_oblivious_trees` 接入 `ObliviousGenerator`（默认 `merge_identical=True`），`gen_header`/`build_so` 透传，合并键为发射后的特征索引与格式化阈值（与生成比较逐位一致），叶值在 double 中累加后按目标类型格式化，保持首次出现顺序：

| 指标 | 生产基线（500 树） | `merge_identical=True`（281 树） | 变化 |
|------|--------------------|----------------------------------|------|
| p50 中位 (ns/tree，按原 500 树摊薄) | 1.002 | 0.722 | −27.9% |
| p99 中位 (ns/tree) | 1.122 | 0.882 | −21.4% |
| 对象指令（向量/非向量） | 2,447（2,357/90） | 1,964（1,909/55） | −483 |
| 函数字节 | 18,699 | 15,443 | −17.4% |
| 只读字节 | 138,688 | 80,740 | −41.8% |
| 组数 / gather / blend | 62 / 62 / 538 | 35 / 35 / 537 | `N_TREES=281, NG=35, REM=1` |
| 误差（100 样本 harness） | 1.353e-6 | 1.420e-6 | `n_gt_1e4=0` |
| 误差（全部 569 / 10,000 压力样本） | — | 2.179e-6 / 1.609e-6 | `n_gt_1e4=0` |

合并版 281=35×8+1 棵，`vgatherdps` 35、`vblendvps` 537、`vpand` 209、`vpor` 175、`vpaddd` 35、`vcmpgtps` 209、`vaddps` 36；`merge_identical=False` 保持原树数与逐位生成路径，`tests/test_merge_identical.py` 覆盖键区分（阈值/特征差异）、叶值求和、空输入、标量与 SIMD 编译精度及 `merge_identical=False`。

**soa 层数组等价类统计**：每棵树签名取 soa 发射的 6 层特征索引与阈值数组切片拼成的完整元组，含补齐节点与格式化 float32 阈值。样本为 breast_cancer 500 棵树 depth=6。CatBoost 500→281 类（非单例 34、最大类 103，可省 219 棵 = 125,049 B = 43.8%）。XGBoost 500→248 类（62、19，252 棵 = 143,892 B = 50.4%）。LightGBM 500→498 类（2、2，2 棵 = 1,142 B = 0.4%）。单树 571 B，基线只读 285,760 B。占比按数组净字节 285,500 B 计，按实测 `.rodata` 计为 43.76%/50.35%/0.40%。CatBoost 与 XGBoost 达到 5% 判据，LightGBM 低于判据记为不适用。soa 当前不走 `merge_identical`，本次只统计不实现原型。

**内层循环代码字节与部分展开**：生产 `blend_regroup` 内层展开区（0x11be~0x589d）为 18,143 B / 2,318 指令，整个 `predict` 函数 18,699 B / 2,447 指令（前置 158 B / 28 指令，尾部 403 B / 101 指令），占 32 KiB L1i 的 55.4%，不是 87% 的估算值。改为表驱动通用组体并分别按 1/2/4 组展开（循环体从 `gfi`/`gth` 载入特征索引 gather 特征、静态阈值比较、索引 OR、末步 gather 叶值并 `addps`）：

| 变体 | 循环体字节/指令 | 函数字节/指令 | p50 中位 (ns/tree) | p99 中位 | 最大绝对误差 | `n_gt_1e4` |
|------|-----------------|---------------|--------------------|----------|--------------|------------|
| 生产全展开专用组块 | 18,143 B / 2,318（内层区） | 18,699 / 2,447 | 1.002 | 1.122 | 1.353e-6 | 0 |
| 通用循环展开 1 组 | 228 B / 44 | 807 / 173 | 3.126 | 3.728 | 1.353e-6 | 0 |
| 通用循环展开 2 组 | 468 B / 84 | 1,047 / 213 | 3.106 | 4.188 | 1.353e-6 | 0 |
| 通用循环展开 4 组 | 959 B / 166 | 1,885 / 360 | 3.006 | 3.486 | 1.353e-6 | 0 |

判读：代码体积缩小约 10~23 倍后 p50 反而上升约 3 倍，展开 1→4 仅从 3.126 降至 3.006（−3.8%），说明当前 L1i 占用 55.4% 未构成瓶颈，成本来自通用循环每层从表载入索引并 gather 特征（失去预广播 blend 与编译期 mask）及循环控制；保留全展开专用组块。

**32 树组 AVX2 原型**：500 棵树按 32 树组重分组为 16 组（35 组中的尾部补齐），AVX2 上每组拆为 4 个 8-lane 子向量分别计算，末尾合并四个累加器。静态与实测：

| 指标 | 8 树组生产基线 | 32 树组原型 |
|------|----------------|-------------|
| 组数 / 子向量 | 62 / 62 | 16 / 64 |
| `vgatherdps` | 62 | 64（16 组×4 子向量，AVX2 下未减少） |
| `vblendvps` / per-tree blend | 538 / 1.084 | 606 / 1.218（子向量层 distinct 特征统计 609 次，实测 606） |
| p50 中位 (ns/tree) | 1.002 | 1.082 |
| p99 中位 (ns/tree) | 1.122 | 1.302 |
| 最大绝对误差 / `n_gt_1e4` | 1.353e-6 / 0 | 1.529e-6 / 0 |
| 对象指令（向量/非向量） | 2,447（2,357/90） | 2,500（2,470/30） |
| 函数字节 / 只读字节 | 18,699 / 138,688 | 19,975 / 141,376 |
| 栈操作数 / ymm 占用 | 828 / 16（最大 15） | 966 / 16（最大 15） |

判读：32 树组 per-tree blend 0.984 是 32-lane 完整层面的统计，AVX2 只有 8-lane 向量，必须拆成 4 个 8-lane 子向量后才能执行，导致 gather 仍为 64 次（不低于 62）且子向量 blend 1.218 高于 8 树组 1.084；p50 1.082 相对当前生产 1.002 慢 8.0%（仅比旧判据 1.122 低 3.6%），判据 p50<1.002 未达，寄存器与指令数上升抵消收益，不实现并停止该方向。

## 当前 auto 选型逻辑

1. 静态护栏计算 LUT k 直方图、累积字节、`padded_simd_lut_bytes`、SoA 填充率与深度、层去重统计（`d1_share`/`symmetry_score`/`estimated_dedup_bytes`）。
2. SoA 护栏改为：`max_depth≤12`；`max_depth≤8` 时豁免填充率下限，只要求补齐后叶数组 `n_trees×2^max_depth×float_bytes ≤ 内存预算`（默认 256 KiB=262,144 B，与去重预算同口径）；`max_depth>8` 时保留填充率≥0.5 且预估只读字节≤预算（`auto_plan.soa_guardrails_ok`）。
3. 可行候选：`branch_free` 恒有；LUT 条件满足时加入 `oblivious_simd/scalar`（同 k 或 padded 字节在预算内）或 `oblivious_hybrid`（混合 k 不补齐），AVX2 时加 `oblivious_hybrid_blend`/`oblivious_hybrid_blend_regroup`，同 k 或 padded 预算内再加 `oblivious_simd_blend_regroup`；SIMD 目标且 float32 且 SoA 护栏满足时加 `soa`；去重判据、深度、float32、AVX2、dedup 预算满足时加 `soa_dedup`/`soa_dedup_blend`。
4. 默认 `measure=True` 时在目标机器上编译并计时每个候选，取最快方法；因此不同 CPU 上最终选型自动适配，不需要手工硬编码机器规则。
5. E7 深度 6 重跑（Zen3）：CatBoost 可行候选 9 个（`branch_free`、`soa`、`soa_dedup`、`soa_dedup_blend`、`oblivious_simd`、`oblivious_simd_blend_regroup`、`oblivious_hybrid`、`oblivious_hybrid_blend`、`oblivious_hybrid_blend_regroup`），选中 `oblivious_simd_blend_regroup` 1.122/1.242、遗憾 1.000；XGBoost 可行候选 5 个（`branch_free`、`soa`、`oblivious_hybrid`、`oblivious_hybrid_blend`、`oblivious_hybrid_blend_regroup`），选中 `soa` 5.128/6.832、遗憾 0.996；LightGBM 可行候选同 5 个，选中 `soa` 5.108/7.252、遗憾 1.000。判据 XGBoost/LightGBM 遗憾≤1.1 达成；「最大遗憾 1.006」仅适用于旧模型配置。
6. 单元测试覆盖与通过状态以 `pytest tests/` 与 CI 实测为准（不同模型库版本的可运行用例数不同，本文不写死数量；`tests/test_auto_selection.py` 含 SoA 护栏 depth≤8 豁免、depth>8 填充率门限与预算门禁用例，`tests/test_cross_sample_simd.py` 覆盖跨样本 8/16 通道）。

## 多请求部署口径与森林切分

- 多请求场景优先使用批量接口：生成器输出 `predict_batch`（`core/generator.py::_generate_batch_predict`，OpenMP `#pragma omp parallel for schedule(static)`，编译需 `-fopenmp`）；E4 已证深度 6/10 批量不小于 16 时跨样本 8 通道吞吐快 4.6~5.7 倍。单请求 `predict` 不内建多线程。
- 批量不可用时的可行路径：把森林切成两个独立函数，由两个线程各自处理不同请求并写独立部分和，末尾无锁合并，避免单请求内切分森林的同步开销（S7 已证单请求内多线程绑核组 p99 全部恶化）。当前未作为公开 API 实现；现有生成器可对树子集分别生成 header，得到两个独立函数。
- 部分和合并是否引入额外误差：CatBoost 500 树分为 prefix/suffix 或 even/odd 各 250 棵树后合并，在 569 测试样本上最大绝对误差 3.180e-6 / 3.599e-6（单 header 4.428e-6）；10,000 压力样本 2.230e-6 / 2.179e-6（单 header 3.189e-6），p99.9 1.909e-6 / 1.452e-6（单 header 2.544e-6），全部 `n_gt_1e4=0`。差异仅来自 float32 求和顺序，不改变误差量级。
- 多 header 同进程加载必须使用唯一 namespace 与符号名，避免 `bench::predict` 一类符号互相劫持。

## 局限性与已知边界

1. **硬件与并发干扰**：上述绝对延迟只在所列 CPU/绑核/兄弟核负载下成立。SMT 兄弟核繁忙会让 max 尾延迟放大一个数量级；性能对比必须固定 CPU、记录 governor 与兄弟核 busy fraction。
2. **权限与硬件性能计数器限制**：本机 Zen3 `perf_event_paranoid=4` 且 `scaling_governor`、`smt/control` 不可写；AWS 目标机 root 可将 `perf_event_paranoid` 设为 `-1` 并实际开关 SMT（SMT 开/关 p50/p99 无显著差异，见阶段 6），但 Nitro 实例不暴露 CPU PMU 设备，`perf stat` 硬件事件仍报 `No supported events`，因此仍不能声称 L1/L2 miss/分支计数器结论。本地 performance 调频 (c) 与本地关闭 SMT (b) 仍缺权限，目标机无 cpufreq 目录。
3. **AVX-512**：本机 Zen3 无 AVX-512；AWS Xeon Platinum 8375C（Ice Lake）已完成 16 通道单样本树组生成器的数值与性能验证（误差门限内、`n_gt_1e4=0`）。深度 6 模型上 16 通道不优于 8 通道：CatBoost 慢 1.01x~1.15x，XGBoost 与 LightGBM 在 0.99x~1.01x 内；`auto` 因此选 8 通道，16 通道仅显式 `target_isa="avx512"` 启用。跨样本 8/16 样本通道已产品化为显式 `method="cross_sample_simd"`（`predict_batch_cols` 列主序批量接口）：AWS Ice Lake 实测 depth 6 批量≥16 时 16 通道比 8 通道慢 7%~11%（批量 1 差异 <1%），depth 10 批量≥16 时快 1.42~1.54x；depth 8/12 中间拐点数据 BLOCKED（AWS 实例已关机且本机无 AVX-512；本地 `-mavx512f -mavx512vl` 编译校验通过、性能未测），当前建议为暂定；不进入 `auto`，16 通道需显式 `target_isa="avx512"`。
4. **方法适用边界**：
   - `soa` / `soa_dedup` / `soa_dedup_blend` 仅 float32 + SIMD 目标（AVX2 或显式 AVX-512），且 `depth<=12`；旧配置 LightGBM 未设 `max_depth` 时实际 depth 15 不满足，但设 `max_depth=6` 后 depth 满足、SoA 可运行并为深度 6 三模型中该模型最快（填充率 0.279，按 `max_depth≤8` 豁免填充率下限、补齐后叶数组 128,000 B ≤ 预算，现已进入 auto 候选并在 E7 中被选中）。
   - LightGBM compact 去重路径是标量 per-tree，无 SIMD feature supply，故 `soa_dedup_blend` 不可用。
   - `oblivious_simd` 会把混合 k 森林补齐到 `2^max_k`，只能用同 k 或 padded 预算内；混合 k 森林应使用 `oblivious_hybrid`/`oblivious_hybrid_blend`/`oblivious_hybrid_blend_regroup`。
   - `*_blend_regroup` 只在 SIMD 目标（AVX2 8 通道 / AVX-512 16 通道）+ float32 的 blend 特征供给路径重排树组，减少 blend 指令数，不减少 LUT 内存；标量、gather 与无 SIMD 环境无收益。
   - `soa_dedup` 的叶表按最大深度补齐，深度大或树多时内存上升；已用 `estimated_dedup_bytes` 做预算门禁，但估算与实际编译产物可能有<5% 偏差，最终以 `.rodata` 实测为准。
5. **性能与精度 tradeoff**：float32 误差典型 1e-06~1.1e-05（569 样本总体 max 8.73e-5、99.9 分位 8.33e-5；10,000 压力样本 max 8.50e-5、99.9 分位 7.61e-5，全部 `n_gt_1e4=0`）；需要严格双精度时用 `accum_double`（p50 约慢 5%~10%，误差可到 8.4e-08）。`partial4` 空闲重测后 p99 3.368 低于 float32 4.710 的 1.5 倍、误差 1.943e-6 介于两者之间，重评为可选中间项（默认仍 float32）；uint16/int16 量化、深度/尾部树截断、Q24/Q16 定点比较等仍淘汰，不作为默认路径。
6. **旧文档数值**：`ADVANCED_METHODS.md`、`METHOD_BEST_SCENARIOS.md`、`treemodel2cpp_benchmark_summary.md` 中的旧延迟来自早期硬件/模型/编译口径，不能与新表混排。
7. **多线程与批量**：单样本绑核场景下多线程普遍恶化 p99，不设默认、不新增单请求内多线程 API；跨样本 8 通道批量仅在批量 ≥16 时有约 4.6~5.7 倍吞吐收益（Zen3 合成模型）；AWS Ice Lake 跨样本 16 样本通道在 depth 6 批量≥16 时比 8 样本慢 7%~11%（无收益）、depth 10 批量≥16 快 1.42~1.54x，depth 8/12 中间点 BLOCKED；跨样本 8/16 通道已产品化为显式 `method="cross_sample_simd"` 的 `predict_batch_cols` 批量接口，不纳入单样本 `predict` 默认路径与 `auto`。多请求优先用 `predict_batch`；批量不可用时可用现有生成器把森林切成两个独立函数，由两个线程处理不同请求并写独立部分和再合并，详见“多请求部署口径与森林切分”。
8. **AVX-512 编译目标风险**：AVX2 8 通道生成器在 Ice Lake 上用 `-march=icelake-server` 编译不保证更快（`oblivious_simd` 实测慢约 11.0%，blend_regroup 更快），16 通道生成器在深度 6 模型上也不快于 8 通道；发布前必须在目标机 benchmark，不能只凭 `-march=native` 或 AVX-512 可用性假定最快。

## 评审记录、已排除方案与 CPU/环境依赖边界

评审流程记录（此前 17 条批注的主题、判定档位与回复明细，对应 Notion 页面表 27）已移出正文，仅保留在项目记录与对应 discussion 线程中；本轮 19 条评论的实测与决策记录在 `memory/experiments.md`。对选型有直接约束的是下方“已排除方案”清单。

### 已排除方案

| 方案 | 排除依据 |
|------|----------|
| 非对称树完美哈希压缩（E8） | 同特征阈值冲突时可行键少于 2^k，但深度 6 全树 feasible/叶为 XGBoost 35,245.9x、LightGBM 3,698.4x（k≤20/12 子集为 2,024.3x / 125.8x），仍无法降到 O(L)；CatBoost 对称树仅省 16.1%，CHD 元数据下界 214,672 B 超过 dense 表 128,000 B，PTHash 下界 120,753 B 仅省约 5.7% 且增加间接查表；仅值去重与两级块可减内存，未入默认 |
| CatBoost 标量 load 替代 gather（S2） | CatBoost gather p50 3.17 低于标量 3.81；LightGBM 三档标量 p50/p99 更低；方法排序依赖模型，现有 oblivious_simd 保留 gather |
| double 累加误差达 1e-9（S6） | 四种方法 double 累加误差均为 8.44e-8，剩余来自叶值 float32 存储；未达 1e-9，仅提供 accum_double 可选参数 |
| 量化与截断近似（S5、E9、Q24/Q16） | S5 uint16 最大绝对误差 2.50e-4；E9 int16/深度截断/尾部树截断最大绝对误差 2.34e-4~2.55；Q24 翻转 1/1,707,000 且 int32 溢出 63,277 个，Q16 翻转 202/1,707,000；均不满足门限或翻转非 0 |
| 绑核多线程改善 p99（S7） | 绑核组 p99 全部恶化；不绑核仅 1000 树 2 线程与 5000 树 4 线程 p99 改善 1.55 倍与 1.83 倍；不设默认、不新增单请求多线程接口 |
| 按字节线性外推延迟 | soa 与 oblivious_simd 的 ns/字节为 1.76e-5 与 2.07e-5；LightGBM dedup_compact 只读约 2.49 MB、p50 18.62 未随字节下降；延迟还受依赖链与数据布局影响 |
| 外部口径数值直接比较 | 旧文档 2.15 与本页 4.26 的模型、机器、编译与计时口径未对齐；不同口径只并列陈述，不作优劣排名 |
| 16/32 树组（d 解耦） | 16 树组 mean d=3.946（>3.3 阈值）、per-tree blend 1.096；32 树组 mean d=6.467、per-tree blend 0.984，但 round7 AVX2 原型 p50 1.082（高于当前生产 1.002 8.0%）、p99 1.302、gather 64 次（不低于 62）、子向量 blend 1.218/树、指令 2,500、只读 141,376 B；AVX2 无 32-lane 向量且寄存器/指令压力抵消收益，判据 p50<1.002 未达，不实现 |
| 相同结构树对合并与死层折叠 | 死层 0/3,000（值域有界前提）不实现；树对 4.62% 口径已纠正为按六层 (feature, threshold) 等价类统计（281 类、最大类 103 棵、可省 219 棵 43.8% ≥5% 判据），已实现 `merge_identical=True` 并将 p50 降至 0.722、p99 0.882、只读 80,740 B |
| 内层循环部分展开（round7） | 生产内层 18,143 B / 2,318 指令占 32 KiB L1i 55.4%；通用循环按 1/2/4 组展开代码缩至 228/468/959 B（函数 807/1,047/1,885 B），p50 3.126/3.106/3.006 均远慢于 1.002，展开 1→4 仅 −3.8%；L1i 非瓶颈，保留全展开专用组块 |
| LUT gather 三变体 | 三变体 p50 1.162~1.222 均高于现状 1.122，保留 `vgatherdps` 现状（blend_regroup 内层 `vgather=0`，末步表查找）；误差口径不优于现状 |
| 两层合并索引与组间交错 | two_layer p50 1.082 但 p99 2.244 退化；interleave2 1.122 无收益；方案一向量域索引累加已由现状实现，均不接入 |
| 叶值压缩 + popcount rank | 只读 285,760 B 已在 L2 内，映射仍 O(2^d)，popcount 可能抵消收益；只在只读数据段有硬预算时实现 |
| 阈值编号化（SoA 节点 5 B→2 B） | `.rodata` 降 26.8%~31.5%，但 p50 延迟升 19.8%~22.7%（CatBoost 5.030/5.972→6.172/6.952、XGBoost 5.170/6.992→6.192/8.436、LightGBM 5.130/5.350→6.252/6.412 ns/tree）；瓶颈在依赖链与条件号间接寻址，不纳入生成器 |
| 16 树组 ymm（AVX-512VL） | CatBoost ymm16 0.998 未快于 ymm8 0.986，zmm16 1.140 更慢；XGBoost/LightGBM 持平；auto 仍选 8 通道 |
| partial4 原淘汰依据 | 原 p99 21.360 来自兄弟核繁忙口径；空闲重测 p99 3.368 ≤ float32 4.710×1.5，重评为可选中间项（默认仍 float32） |
| 标量部分和/insert 累加变体（round6） | `acc_scalar_partial2/4/lane8` p50 1.182~1.282、`acc_vec_insert1/4` 1.202~1.242，均慢于基线 1.122；500 条 `vaddss` 已分布在多个目的地寄存器而非单链，不采用 |
| 寄存器常驻预广播（round6） | `reg_direct_bcast` p50 1.062（<1.122）且非向量 995（-4）、栈 804→704，单独达标；但与向量叶累加组合 p50 同为 1.002 无额外收益，不接入生成器 |
| 局部搜索/ILS 重分组（round6） | mean d 2.457→2.320 未达 <2.0 判据（blend 542→491、p50 1.062）；贪心已接近局部最优，停止 |
| LUT 跨树交织布局（round6） | 全量 p50 1.162 慢于基线 1.122；gather 边际成本 0.422→0.362 仅降 14.2%（86% 留存），成本来自微码/端口而非缓存行，停止布局方向 |
| 跨样本 16 样本通道 depth 8/12 拐点 | BLOCKED：需 AVX-512 机器补测；本地编译校验通过但无法测性能，当前 depth≥10 建议为暂定 |

### CPU 或环境依赖边界

| 项目 | 依赖因素 | 实测证据 | 结论边界 |
|------|----------|----------|----------|
| 绝对延迟数字 | CPU 型号、频率、负载、编译器与编译目标 | CatBoost oblivious_simd 在本机 3.15、在 Ice Lake 2.14；e1_blend 为 1.62 对 1.81；soa_dedup 为 2.52 对 3.18 | 只在同机同口径内比较，不跨机排名 |
| 编译目标与编译器版本 | 指令集目标与 g++ 版本 | 同机 Ice Lake 目标编译 oblivious_simd 2.14、AVX2 目标编译 1.93。原生 g++ 15.2 对交叉 g++ 13.3：branch_free 6.22 对 6.51，XGBoost oblivious_simd 5.61 对 6.11 | 不能假定 `-march=native` 或新编译器更快，发布前在目标机实测 |
| SMT 与兄弟核负载 | SMT 开关、兄弟核忙闲与系统负载 | 本机 E5 空闲物理核使 p99 16.93 降至 3.79、max 877.57 降至 77.55；AWS SMT 开关 oblivious_simd 为 2.14/2.17 对 2.14/2.18 | E5 兄弟核归因仅限本机高负载；AWS 空闲单核 SMT 开关差异在 2% 以内 |
| 频率调节与调度 | scaling_governor 与 cgroup CPU 配额 | 本机 schedutil 不可写；AWS 无 cpufreq 目录；S7 cgroup 配额 100000 | performance 调频仍阻塞，多线程 p99 不外推 |
| 硬件性能计数器 | CPU PMU 与 perf_event_paranoid | 本机参数为 4；AWS root 设为 -1 后仍报 No supported events | 无 IPC、缓存与分支缺失结论，仅用纯计时与工作集解释 |
| 指令集与生成器实现 | AVX2 与 AVX-512 可用性 | Zen3 无 AVX-512；AWS Ice Lake 16 通道生成器误差超限样本 0，深度 6 模型 p50 相对 8 通道为 0.99x~1.15x（不更快）；自动选型默认 8 通道；跨样本 16 样本通道 depth 8/12 拐点 BLOCKED（本地仅编译校验通过） | SIMD 方法需 AVX2；16 通道显式 opt-in，不由 auto 启用 |
| 多线程尾延迟 | 绑核、调度、cgroup 与 SMT | S7 绑核组 p99 全部恶化；不绑核仅两档达 1.5 倍；逐样本最大差为 0 | 不设默认、不新增接口；p99 数值仅本机口径 |
| 自动选型结果 | 目标机构建期微基准 | 旧配置真实模型最大遗憾 1.006；深度 6 改护栏后 E7 重跑三模型遗憾 1.000/0.996/1.000；XGBoost 旧配置由静态 oblivious_simd 改为 branch_free | 选中方法随目标机变化，不写死全局默认 |
| 批量吞吐幅度 | 跨样本实现与 CPU | Zen3 1000 树合成模型 depth 6/10 批量不小于 16 时 xs8 快 4.6~5.7 倍；AWS Ice Lake 同口径 xs16 在 depth 6 批量≥16 时比 xs8 慢 7%~11%（无收益），depth 10 批量≥16 快 1.42~1.54x | 批量幅度不作跨机保证；跨样本 8/16 通道已产品化为显式 `cross_sample_simd`，`auto` 不启用，单样本口径不变 |

依赖硬件或权限的项目保持阻塞：perf 硬件计数器需物理机（bare-metal）或 PMU 实例（Nitro 无 CPU PMU），16 通道更慢的微架构定量拆分因此无法验证；performance 调频需 cpufreq 写权限，本机关闭 SMT 需 root 权限。

### 可跨环境重复的可靠结论

| 类别 | 可靠结论 | 跨环境验证证据 |
|------|----------|----------------|
| 预测正确性 | 全部转换产物输出正确 | 本地 Zen3、AWS 交叉 ICE/AVX2、AWS 原生 GCC 15 与 SMT 开关下 n_gt_1e4=0、corr=1；569 测试样本 float32 max 8.73e-5、99.9 分位 8.33e-5，10,000 压力样本 max 8.50e-5、99.9 分位 7.61e-5；double 8.44e-8；等价求和变体逐样本最大差 0 |
| 数据表规模与结构规律 | 只读字节由模型结构与生成器决定；LUT 每项 4 字节、共 2^k 项；k 与填充率由模型统计 | CatBoost soa 285,760 B、branch_free 36,508 B；原生与交叉产物差不超过 136 B（小于 0.11%，属编译器常量与对齐差异，数据表一致；表 9 S6 的 68 B 同属此类）；旧配置填充率 CatBoost 100%、XGBoost 9.26%、LightGBM 约 0.03%，深度 6 重测 XGBoost 36.4%、LightGBM 27.9% |
| 算法结构与理论边界 | 非对称树可行键虽可少于 2^k，但仍远大于叶数 L（深度 6 全树 XGBoost 35,245.9x、LightGBM 3,698.4x），无法降到 O(L)；CatBoost 对称树仅省 16.1%；有效 k 无冗余位；近似路线未过门限 | E8 可行键精确统计；S4 可降位占比 0.40% 与 0.65%；E9 各变体全部淘汰 |
| 同机相对排序 | 同机、同编译目标、同计时口径内 3 次重复中位数可复现 | 本机与 AWS 各自对比均按此口径；跨机排序不保证一致 |
| 依赖链机制方向 | 特征供给与依赖链是主要矛盾，预广播 blend 在两个 CPU 上均快于 gather | 本机 gather 3.17 对 blend 1.62；AWS 2.14 对 1.81；特征值换常数 0.70 对 3.15 |
| 近似方案淘汰 | int16/uint16 量化、深度截断、尾部树截断未同时满足相关系数与最大绝对误差门限 | S5 最大误差 2.50e-4；E9 各变体全部失败，不纳入生成器 |
| 精度误差量级 | float32 累加误差约 1e-5（569/10,000 样本最坏 8.73e-5/8.50e-5），double 累加约 8.44e-8，剩余来自叶值 float32 存储 | 本地与 AWS 一致，超 1e-4 样本数均为 0；全部样本超 1e-4 计数 0 |
| 向量叶累加机制 | float32 + SIMD 且 `accum_double=False` 时每树组一次向量 gather + `addps` 累加、末尾水平求和，误差与正确性在门限内且指令数近似减半 | 三路径单测精确性通过；CatBoost 500 树 depth=6 三次重复 p50 1.002、误差 1.353e-6、`n_gt_1e4=0`、指令 4,140→2,447；`soa` 三模型 p50 降 4.4%~8.3%、569 样本 max 7.63e-5、`n_gt_1e4=0`；`accum_double=True`/double 仍走标量 |
| 等价类合并机制 | 各层 (feature, threshold) 相同的 oblivious 树可合并叶值表，只改变 float32 求和顺序，数学精确 | 500 树按六层等价类为 281 类（可省 219 棵 43.8%，≥5% 判据）；合并版 p50 0.722、p99 0.882、569 样本 max 2.179e-6、10k 样本 1.609e-6、`n_gt_1e4=0`、指令 2,447→1,964；标量/SIMD 编译单测精确性通过，`merge_identical=False` 保持原树数 |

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

脚本使用与本文相同的模型种子、编译 flags、预热/重复/计时口径，输出每个模型 × 方法的 p50/p99/max、`.rodata`、`max_abs_err`、objdump 指令计数（含 `avx512_zmm_or_mask_count`）与环境信息（CPU、lscpu 关键字段、governor、SMT、perf paranoid、g++ 版本、实际编译 flags、兄弟核忙占比）。`--flags` 可覆盖共享库编译参数以对比不同指令集目标；脚本默认所有产物落在 `.var/bench/`，不写系统临时目录。误差扩展统计与区间数据来自 `.var/round5/sibling_lscpu_error.json`，部署口径与森林切分误差来自 `.var/round5/forest_split.json`，其余 round5 数据见 `.var/round5/*.json`。

3. 对比必须保证：同一模型种子与划分、同一编译 flags、同一绑核/预热/重复设置；只比较同表同行的机器结果，不跨口径比较。
4. 合并建议：对每台机器分别记录结果，按 CPU 型号分组取方法间排序；若新机器上某候选在 CatBoost/XGBoost/LightGBM 三类模型都稳定优于当前候选，并给出 ≥3 次重复的统计结果，再调整 `auto_plan.py` 判据或候选集合，并在本文档表格新增一行（附机器环境）。不要在未复测前把单机结论写成全局默认。
5. **支持 AVX-512 的机器**：`-march=native` 会自动启用 AVX-512，`benchmark_variants.py` 可直接运行；默认生成器仍为 AVX2 8 通道 intrinsics（16 通道需显式 `target_isa="avx512"`，见阶段 7），实测新编译目标可能反而略慢（阶段 6：`oblivious_simd` 慢约 11.0%），必须与 AVX2 目标编译在同一机器对照（如 `-march=haswell -mavx2`），再决定是否合并结果。若目标机无编译器，可在其他机器用目标 flags 编译后上传运行，并记录目标机 `lscpu`、glibc、`taskset` 与编译 flags。
6. `auto` 本身在构建期对目标机器实测可行候选，因此普通用户无需手工合并结果：直接在目标机器使用默认 `auto` 即可获得该机器最优可行方法；`benchmark_variants.py` 的结果用于审计、对比和推动新候选/判据。

## BLOCKED 清单与解锁判据

| 项目 | 阻塞原因 | 解锁判据 | 解锁后动作 |
|------|----------|----------|------------|
| perf 硬件计数器 | 本机 `perf_event_paranoid=4`；AWS root 已设 `-1` 但 Nitro 无 CPU PMU 设备，`perf stat -e cycles,instructions,cache-misses` 报 `No supported events` | 使用 bare-metal 或暴露硬件 PMU 的实例/权限 | 采集 cache miss/branch 计数并与工作集推断交叉验证 |
| 阶段 4 (b) 本机关闭 SMT | 本机 `smt/control` 不可写（AWS root 已解锁并完成 SMT 开/关对照，无显著 p50/p99 差异） | 本机由运维/root 关闭 SMT | 如需本机口径对齐，在本机重测 busy fraction |
| 阶段 4 (c) performance 调频 | 仍无 cpufreq 写权限；本机 E5 空闲重测与 round5 空闲重测均已完成，仅调频对照未做 | root/运维写入或授权 | 重跑 E5 四环境确认 governor 影响 |
| 跨样本 16 样本通道 depth 8/12 拐点 | AWS Ice Lake 实例 `ubuntu@3.115.14.3` 已关机且本机无 AWS 控制凭据/CLI；本地 Zen3 无 AVX-512，仅完成 `-mavx512f -mavx512vl` 编译校验 | 用户重启 AWS Ice Lake 实例或提供其他 AVX-512 机器 | 在目标机用 E4 同口径（1000 树、100 特征、500 样本）测 depth 8/12、批量 16/100 的 xs16/xs8 延迟比，确定拐点后更新方法选用建议表 |
