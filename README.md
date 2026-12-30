# treemodel2cpp

将 LightGBM/XGBoost/CatBoost 树模型编译为 **零依赖 .so 共享库**，提供 C API `float predict(float* fv)`。

发行名与导入包均为 `treemodel2cpp`。

## 功能特性

- 一行代码将模型编译为 .so，可被任何语言通过 ctypes/dlopen/FFI 调用
- 零 libstdc++ 依赖 (`-static-libstdc++ -static-libgcc`)
- 自动检测 g++ 支持的最高 C++ 标准
- 精度: float32 输出与 Python 框架最大绝对误差典型 1e-6~1e-4（深度 6 全部测试样本 569 个实测 max 8.73e-5、99.9 分位 8.33e-5；10,000 压力样本 max 8.50e-5、99.9 分位 7.61e-5），全部样本 `n_gt_1e4=0`；`accum_double=True` 可降至 8.44e-8（剩余来自叶值 float32 存储）

## 安装

```bash
pip install treemodel2cpp

# 可选：安装模型框架依赖
pip install "treemodel2cpp[models]"
```

源码开发安装：

```bash
pip install -e ".[dev]"
```

## 快速开始

### 命令行 (推荐)

```bash
# 从 joblib/pickle 模型直接编译为 .so
python3 model2so.py --modelpath model.joblib --savepath model.so

# 指定方法和编译器
python3 model2so.py --modelpath model.joblib --savepath model.so \
    --method soa --compiler /usr/bin/g++-13

# 强制 C++ 标准
python3 model2so.py --modelpath model.joblib --savepath model.so --std c++20
```

### Python API

```python
import treemodel2cpp

# 编译为 .so (自动检测 C++ 标准，零 libstdc++ 依赖)
treemodel2cpp.build_so(model, save_path="model.so", method="soa")

# 或生成 C++ 头文件
treemodel2cpp.gen_header(model, save_path="model.hpp", method="branch_free")
```

### 调用 .so

**Python (ctypes)**

```python
import ctypes

lib = ctypes.CDLL("./model.so")
lib.predict.restype = ctypes.c_float
lib.predict.argtypes = [ctypes.POINTER(ctypes.c_float)]

fv = (ctypes.c_float * 10)(0.1, 0.2, 0.3, ...)
result = lib.predict(fv)
```

**C++ (dlopen)**

```cpp
#include <dlfcn.h>
#include <iostream>

int main() {
    void* handle = dlopen("./model.so", RTLD_NOW);
    if (!handle) {
        std::cerr << dlerror() << std::endl;
        return 1;
    }

    typedef float (*PredictFn)(float*);
    PredictFn predict = (PredictFn)dlsym(handle, "predict");

    float features[] = {0.1f, 0.2f, 0.3f, /* ... */};
    float result = predict(features);
    std::cout << "prediction: " << result << std::endl;

    dlclose(handle);
    return 0;
}
```

编译: `g++ -std=c++17 main.cpp -ldl -o main`

**C++ (编译时链接)**

```cpp
// main.cpp
#include <iostream>

extern "C" float predict(float* fv);

int main() {
    float features[] = {0.1f, 0.2f, 0.3f, /* ... */};
    float result = predict(features);
    std::cout << "prediction: " << result << std::endl;
    return 0;
}
```

编译: `g++ -std=c++17 main.cpp model.so -o main`

## 方法选择

`method="auto"`（默认）按可计算护栏生成可行候选，并在目标机器上做构建期微基准选出最快方法：

1. **oblivious LUT**：每棵树计算 k = 唯一 `(feature, threshold)` 对数；仅考虑 k ≤ 20。预算默认 256 KiB。按 k 分组计算 LUT 字节；`oblivious_simd` 会补齐到 `2^max_k`，仅在全部树同 k 或 padded 字节 `n_trees×2^max_k×4 ≤ 预算` 时进入候选：
   - 同 k 且 SIMD 目标（AVX2/AVX-512）+ float32 → `oblivious_simd`，否则 `oblivious_scalar`；SIMD + float32 时增加 `oblivious_simd_blend_regroup`
   - k 混合 → `oblivious_hybrid`（按 k 分组不补齐），SIMD 时增加 `oblivious_hybrid_blend` 与 `oblivious_hybrid_blend_regroup`
2. **SoA 护栏**：SIMD 目标且 float32、`max_depth ≤ 12`；`max_depth ≤ 8` 时豁免填充率下限，只要求补齐后叶数组 `n_trees×2^max_depth×float_bytes ≤ 内存预算`（与去重同口径 262,144 B）；`max_depth > 8` 时要求填充率 `总叶数/(树数×2^max_depth) ≥ 0.5` 且预估只读字节 ≤ 预算 → `soa`
3. **层去重护栏**：`d1_share ≥ 0.5` 或（填充率 ≥ 0.5 且对称度 ≥ 0.8），`max_depth ≤ 12`、float32、AVX2，且预估 dedup 字节 ≤ 预算 → `soa_dedup`（AVX2 再加 `soa_dedup_blend`）
4. `branch_free` 恒可用；`auto` 编译并计时可行候选后选择最快者

默认建议：能在目标机器跑构建期微基准（`method="auto"` 默认 `measure=True`）时直接用 `auto`；微基准不可用或需要可复现固定产物时按下方“方法选用建议”表手选方法。深度 6 三个模型在 `auto` 下遗憾值均 ≤1.0（见“`auto` 构建期选型实测”）。

调用 `treemodel2cpp.analyze_auto_selection(model)` 可读取 `k_histogram`、`lut_memory_bytes`、`padded_simd_lut_bytes`、`fill_rate`、`estimated_soa_bytes`、`dedup_eligible`、`d1_share`、`symmetry_score`、`estimated_dedup_bytes` 与选型 `reason`。

`float_type="float"` 且 `accum_double=False` 的 SIMD LUT 生成路径（`oblivious_simd*`、`oblivious_hybrid*` 的 SIMD/blend/regroup 变体）已用向量寄存器累加叶值：每个树组一次 `i32gather` 取 8/16 个 lane 的叶值，`addps` 累加到向量累加器，末尾做一次水平求和；`accum_double=True` 或 `float_type="double"` 仍走标量累加保持双精度。

### 目标 CPU 参数 (`target_isa`)

`gen_header`、`build_so`、`select_method`、`analyze_auto_selection` 都接受一个简单的 `target_isa` 参数，自动决定支持的算子集、生成器 lane 宽度与编译 flags：

| `target_isa` | 生成行为 | 编译 flags |
|--------------|----------|------------|
| `"auto"`（默认） | 读取 `/proc/cpuinfo`：有 AVX2 用 8 通道、否则标量；`-march=native` 让 Ice Lake 等自动使用 EVEX blend 降级 | 对应 ISA |
| `"avx2"` | 8 通道 AVX2 intrinsics（`__m256`） | `-mavx2` |
| `"avx512"` | 显式 16 通道 AVX-512F intrinsics（`__m512`，仅 float32） | `-mavx512f -mavx512vl` |
| `"scalar"` | auto 不选 SIMD LUT 方法；显式指定 SIMD 方法报错 | 无 SIMD 强制 flags |

`auto` 在 AVX-512 机器上仍选 8 通道生成器：AWS Ice Lake 深度 6 实测单样本树组 16 通道不优于 8 通道（CatBoost 慢 1.01x~1.15x，如 `blend_regroup` 1.138 vs 0.986 ns/tree；XGBoost 与 LightGBM 在 0.99x~1.01x 内），而 `-march=native` 仍可把 AVX2 源码的 blend 编译为 EVEX 指令。进一步用 256 位 ymm（AVX-512VL）跑 16 树组的 `blend_regroup` 与 ymm 8 通道、zmm 16 通道同机对照：CatBoost ymm16 0.998/1.066 慢于 ymm8 0.986/1.054，zmm16 1.140/1.202；XGBoost 三者 p50 5.258/5.258/5.266，LightGBM 14.370/14.320/14.408。ymm16 未快于 ymm8，确认单样本树组路径瓶颈在每树工作量与索引链而非 lane 宽度，`auto` 不启用 16 树组 ymm。跨样本路径已产品化为显式 `method="cross_sample_simd"`：列主序批量接口 `predict_batch_cols` 默认生成 AVX2 8 样本通道，显式 `target_isa="avx512"` 生成 AVX-512F 16 样本通道；AWS Ice Lake 实测 16 样本通道在 depth 6 批量 ≥16 时比 8 样本慢 7%~11%，depth 10 批量 ≥16 时快 1.42~1.54x（见“多请求部署口径”）；depth 8/12 中间拐点尚缺数据（BLOCKED，需 AVX-512 目标机），当前 depth≥10 建议为暂定。该方法不进入 `auto`（`auto` 为单样本构建期选型）；单样本树组需要 16 通道时显式传 `target_isa="avx512"`。

```python
# 显式使用 16 通道 AVX-512F 生成器（仅 float32）
treemodel2cpp.build_so(model, save_path="model.so", target_isa="avx512")
# 显式限定 AVX2 部署兼容（例如发布到只保证 AVX2 的机器）
treemodel2cpp.build_so(model, save_path="model.so", target_isa="avx2")
```

优化过程、失败方案、性能边界、BLOCKED 项与其他机器复现/结果合并流程见 [docs/OPTIMIZATION_HISTORY_AND_LIMITS.md](docs/OPTIMIZATION_HISTORY_AND_LIMITS.md)；跨机器统一基准脚本：`python3 tools/benchmark_variants.py`。

## 使用头文件 (C++)

### 1. 生成头文件

```python
import lightgbm as lgb
import treemodel2cpp

model = lgb.train(params, train_data, num_boost_round=100)

# auto（默认，按 k 直方图/累积 LUT 字节预算与 SoA 护栏选型）
treemodel2cpp.gen_header(model, save_path="model.hpp", namespace="ml")

# 显式指定方法
treemodel2cpp.gen_header(model, save_path="model.hpp", method="oblivious_hybrid", namespace="ml")
treemodel2cpp.gen_header(model, save_path="model.hpp", method="branch_free", namespace="ml")
```

### 2. predict 重载

每个头文件都提供以下 4 种调用方式:

| 重载 | 签名 | 适用场景 |
|------|------|---------|
| C 数组 | `predict(const float* fv, size_t n_features)` | 最高性能，跨语言互操作 |
| `std::vector` | `predict(const std::vector<float>& fv)` | 便利调用，自动推导长度 |
| `std::array` | `predict(const std::array<float, N>& fv)` | 编译时已知特征数，零开销 |
| 批量预测 | `predict_batch(const float*, size_t n_samples, size_t n_features, float* results, int n_threads=0)` | 多样本并行 (OpenMP)；多请求部署优先用此接口 |

### 3. 完整示例

```cpp
#include "model.hpp"
#include <array>
#include <iostream>
#include <vector>

int main() {
    // C 数组 (最高性能)
    float raw[] = {0.1f, 0.2f, 0.3f, /* ... */};
    float r1 = ml::predict(raw, 50);

    // std::vector (便利调用)
    std::vector<float> vec = {0.1f, 0.2f, 0.3f, /* ... */};
    float r2 = ml::predict(vec);

    // std::array (编译时已知大小)
    std::array<float, 50> arr = {0.1f, 0.2f, 0.3f, /* ... */};
    float r3 = ml::predict(arr);

    // 批量预测 (1000 样本，OpenMP 并行)
    std::vector<float> features(1000 * 50, 0.1f);
    std::vector<float> results(1000);
    ml::predict_batch(features, 1000, results);

    std::cout << "prediction: " << r1 << std::endl;
    return 0;
}
```

### 4. 编译

```bash
# soa 方法 (需要 AVX2)
g++ -std=c++17 -O3 -march=native -o main main.cpp

# branch_free 方法
g++ -std=c++17 -Os -o main main.cpp

# 批量预测 (启用 OpenMP)
g++ -std=c++17 -O3 -march=native -fopenmp -o main main.cpp
```

## 性能测试

### 多请求部署口径：批量优先，避免单请求内多线程

- 多请求场景优先使用批量接口：生成器输出 `predict_batch`（`core/generator.py::_generate_batch_predict`，OpenMP `#pragma omp parallel for schedule(static)`，编译需加 `-fopenmp`）。Zen3 1000 树、100 特征合成模型上深度 6/10 批量不小于 16 时跨样本 8 通道吞吐快 4.6~5.7 倍；AWS Ice Lake 同口径补测 16 样本通道（AVX-512）：depth 6 批量 ≥16 时比 8 样本通道慢 7%~11%（未见收益），depth 10 批量 16/100/500 时快 1.42~1.54x；单样本 `predict` 不内建多线程。跨样本 8/16 通道已产品化为显式 `method="cross_sample_simd"`（`predict_batch_cols` 列主序批量接口，AVX2 8 通道，显式 `target_isa="avx512"` 为 16 通道），不进入 `auto`；16 通道建议用于 depth≥10 且批量 ≥16，depth 6 批量场景用 8 通道。
- 批量不可用时的可行路径：把森林切成两个独立函数，各自处理不同请求并写独立部分和，末尾无锁合并，避免单请求内切分森林的同步开销（S7 已证单请求多线程绑核组 p99 全部恶化）。当前未作为公开 API 实现；现有生成器可对树子集分别生成 header，合成为两个独立函数。
- 部分和合并误差：CatBoost 500 树分为 prefix/suffix 或 even/odd 各 250 棵树后合并，569 测试样本最大绝对误差 3.18e-6 / 3.60e-6，10,000 压力样本 2.23e-6 / 2.18e-6（单 header 为 4.43e-6 / 3.19e-6，量级相同，全部 `n_gt_1e4=0`）；差异仅来自 float32 求和顺序。
- 多 header 同进程加载时必须使用唯一 namespace 与符号名，避免 `bench::predict` 一类符号互相劫持。

### 典型对比测试：500 棵树、深度 6（CatBoost / XGBoost / LightGBM）

统一口径：sklearn `breast_cancer`（30 特征，469 训练 / 100 测试，`random_state=42, stratify=y`），同一台机器、同一组编译 flags、同一次基准中生成三个深度 6 模型并测试深度 6 单样本可用方法。硬件为 AMD EPYC 7543（Zen3，无 AVX-512；lscpu：Thread(s) per core=2、Core(s) per socket=32、Socket(s)=2），g++ 13.3.0，`-std=c++17 -O3 -march=native -mavx2 -fno-omit-frame-pointer`，`taskset` 绑定空闲物理核，测量期间兄弟核忙占比中位 ≤0.101；每方法 3 次独立重复中位数，每次 2000 轮 × 100 样本，预热 200 轮，报告 p50/p99（ns/tree）。AWS 列机器为 Intel Xeon Platinum 8375C 2 vCPU（Ice Lake；Thread(s) per core=2、Core(s) per socket=1、Socket(s)=1，两个 vCPU 为同一物理核），兄弟核忙占比 ≤0.027。全部已测方法 569 个测试样本 `n_gt_1e4=0`，最大绝对误差 max 8.73e-5（LightGBM `soa`/`soa_dedup`/`soa_dedup_blend` 三者同值）、99.9 分位 8.33e-5；10,000 压力样本 max 8.50e-5、99.9 分位 7.61e-5。表 24/25 每格 3 次重复的 min/max 区间、差异小于区间的格子、兄弟核空闲重测与 lscpu 见 docs `OPTIMIZATION_HISTORY_AND_LIMITS.md`“重复区间与兄弟核条件”小节。

模型配置与实测结构：

| 模型 | 训练参数 | 实际结构与填充率 |
|------|----------|------------------|
| CatBoost | `iterations=500, depth=6, learning_rate=0.1, random_seed=42` | 500 棵深度 6（k=6），平均叶数 64.0，fill=1.000 |
| XGBoost | `num_boost_round=500, max_depth=6, eta=0.1, seed=42, min_child_weight=0, lambda=0` | 500 棵深度 6，平均叶数 23.27，fill=0.364，max k=33 |
| LightGBM | `num_boost_round=500, max_depth=6, num_leaves=64, min_child_samples=20, min_sum_hessian_in_leaf=0, min_split_gain=0` | 499 棵深度 6 + 1 棵深度 5，平均叶数 17.82，fill=0.279，max k=23 |

深度 6 单样本可用方法详细对比（含 `if_else`；`if_else` 用于小模型或核对生成代码，不参与 `auto` 候选，其 AWS 列未测；`cross_sample_simd` 走 `predict_batch_cols` 跨样本批量接口，不在本表；`auto` 为选型入口，构建期实测结果另见下表）。Zen3 列为本地实测（`if_else` 为同机同 flags 补充实测），AWS 列为同一模型在 Ice Lake 2 vCPU 空闲实例上 g++ 15.2.0 `-march=native` 的实测；`Zen3 相对最快` 为该模型内 p50 与该模型 Zen3 最快 p50 的比值。三模型 `soa` 行的 Zen3 数值与误差为 round7 向量叶累加实测（每模型 3 次独立脚本重复取中位数，误差为 100 样本口径），其余方法及 AWS 列为 round5/6 实测（AWS `soa` 未做向量叶重测）：

| 模型 | 方法 | Zen3 p50/p99 (ns/tree) | AWS 原生 p50/p99 (ns/tree) | Zen3 相对最快 | `.rodata` (B) | 最大绝对误差 |
|------|------|------------------------|----------------------------|---------------|---------------|--------------|
| CatBoost | `branch_free` | 8.356 / 14.486 | 6.218 / 12.356 | 7.45x | 36,508 | 2.55e-06 |
| CatBoost | `if_else` | 10.500 / 17.774 | — | 9.36x | 73,784 | 2.55e-06 |
| CatBoost | `soa` | 4.808 / 5.090 | 6.728 / 7.012 | 4.29x | 285,760 | 1.79e-06 |
| CatBoost | `soa_dedup` | 2.546 / 2.704 | 3.224 / 3.276 | 2.27x | 143,308 | 9.95e-06 |
| CatBoost | `soa_dedup_blend` | 2.384 / 2.504 | 2.144 / 2.194 | 2.12x | 141,968 | 9.95e-06 |
| CatBoost | `oblivious_simd` | 3.146 / 3.326 | 2.144 / 2.174 | 2.80x | 151,872 | 2.79e-06 |
| CatBoost | `oblivious_scalar` | 3.126 / 3.266 | 3.200 / 3.216 | 2.79x | 152,000 | 9.95e-06 |
| CatBoost | `oblivious_hybrid` | 3.164 / 3.326 | 2.146 / 2.174 | 2.82x | 151,872 | 2.79e-06 |
| CatBoost | `oblivious_hybrid_blend` | 1.482 / 1.584 | 1.256 / 1.274 | 1.32x | 141,920 | 2.79e-06 |
| CatBoost | `oblivious_simd_blend_regroup` | 1.122 / 1.222 | 0.986 / 1.054 | 1.00x | 138,656 | 3.99e-06 |
| CatBoost | `oblivious_hybrid_blend_regroup` | 1.122 / 1.222 | 0.986 / 1.056 | 1.00x | 138,656 | 3.99e-06 |
| XGBoost | `branch_free` | 8.016 / 18.554 | 5.410 / 15.402 | 1.65x | 21,396 | 5.34e-05 |
| XGBoost | `if_else` | 9.638 / 18.174 | — | 1.99x | 22,672 | 5.34e-05 |
| XGBoost | `soa` | 4.848 / 5.510 | 6.662 / 6.926 | 1.00x | 285,760 | 7.25e-05 |
| XGBoost | `soa_dedup` | 6.914 / 7.074 | 8.586 / 8.870 | 1.43x | 233,552 | 1.91e-06 |
| XGBoost | `soa_dedup_blend` | 6.614 / 6.774 | 8.390 / 8.784 | 1.36x | 232,944 | 1.91e-06 |
| XGBoost | `oblivious_simd` | 不可用（max k=33 > 20） | — | — | — | — |
| XGBoost | `oblivious_scalar` | 不可用（max k=33 > 20） | — | — | — | — |
| XGBoost | `oblivious_hybrid` | 8.316 / 19.476 | 5.306 / 15.500 | 1.72x | 38,112 | 5.72e-05 |
| XGBoost | `oblivious_hybrid_blend` | 8.076 / 19.136 | 5.252 / 15.188 | 1.67x | 38,112 | 5.72e-05 |
| XGBoost | `oblivious_simd_blend_regroup` | 不可用（max k=33 > 20） | — | — | — | — |
| XGBoost | `oblivious_hybrid_blend_regroup` | 8.096 / 19.036 | 5.330 / 15.600 | 1.67x | 38,112 | 5.72e-05 |
| LightGBM | `branch_free` | 14.546 / 19.236 | 14.614 / 20.492 | 2.98x | 35,332 | 1.10e-05 |
| LightGBM | `if_else` | 17.872 / 24.806 | — | 3.65x | 40,312 | 1.10e-05 |
| LightGBM | `soa` | 4.890 / 5.930 | 6.764 / 6.954 | 1.00x | 285,760 | 1.62e-05 |
| LightGBM | `soa_dedup` | 6.814 / 6.972 | 8.720 / 9.022 | 1.39x | 221,184 | 7.80e-05 |
| LightGBM | `soa_dedup_blend` | 6.552 / 6.914 | 8.370 / 8.748 | 1.34x | 222,016 | 7.80e-05 |
| LightGBM | `oblivious_simd` | 不可用（max k=23 > 20） | — | — | — | — |
| LightGBM | `oblivious_scalar` | 不可用（max k=23 > 20） | — | — | — | — |
| LightGBM | `oblivious_hybrid` | 13.606 / 18.596 | 14.236 / 19.554 | 2.78x | 277,696 | 9.90e-06 |
| LightGBM | `oblivious_hybrid_blend` | 13.986 / 18.596 | 14.304 / 20.438 | 2.86x | 277,856 | 9.90e-06 |
| LightGBM | `oblivious_simd_blend_regroup` | 不可用（max k=23 > 20） | — | — | — | — |
| LightGBM | `oblivious_hybrid_blend_regroup` | 13.624 / 18.134 | 14.332 / 19.722 | 2.79x | 277,888 | 9.90e-06 |

方法选用建议（依据上表与模型结构；先查表 17 的四个量：填充率、对称度、`d1_share`、max k）：

| 情况 | 先查的量 | 选什么 | 依据与代价 |
|------|----------|--------|------------|
| 能在目标机跑构建期微基准（默认） | — | `auto` | 旧配置最大遗憾 1.006；深度 6 在旧填充率护栏下遗憾 1.56/2.66，修改护栏后 E7 重跑为 CatBoost 1.000、XGBoost 0.996、LightGBM 1.000 |
| 对称树、全部树同 k≤20、填充率接近 1、float32+AVX2 | 填充率、max k、对称度 | `oblivious_simd_blend_regroup`；k 混合用 `oblivious_hybrid_blend_regroup` | Zen3 1.122/1.222、Ice Lake 0.986/1.054；只读 138,656 B；`oblivious_hybrid_blend` 慢 1.32x，`soa_dedup_blend` 慢 2.1x |
| 非对称树、最大深度≤8、填充率<0.5、float32+AVX2 | 填充率、最大深度 | `auto`（改护栏后候选含 `soa` 并在构建期微基准选中）；`max_depth>8` 且填充率<0.5 时 `auto` 不选 `soa`，须显式传 `method="soa"` | XGBoost Zen3 4.848/5.510、LightGBM 4.890/5.930；旧护栏下未选 `soa` 的代价为 1.56 与 2.66 倍（现已消除） |
| 非对称树、填充率≥0.5、最大深度≤12 | 填充率、`d1_share`、对称度 | `auto`（候选含 `soa` 与去重方法） | 表 17 判据与上表实测 |
| 需要 SoA 兼容路径且树高度对称 | `d1_share`、对称度、填充率 | `soa_dedup_blend` | CatBoost Zen3 2.384/2.504、AWS 2.144/2.194，仍慢于 `blend_regroup` 约 2.1 倍；XGBoost/LightGBM 上 `soa_dedup*` 慢于 `soa` |
| 误差要求严于 1e-5 | 误差门限 | 任意方法加 `accum_double=True` | 误差 8.444e-8，延迟增加 5%~10% |
| 标量目标（无 AVX2） | `target_isa` | `auto`：CatBoost 选 `oblivious_scalar`，XGBoost/LightGBM 选 `oblivious_hybrid` | CatBoost `oblivious_scalar` 3.308/5.890（`branch_free` 8.856/15.030）；XGBoost `oblivious_hybrid` 8.214/19.876（`branch_free` 8.274/20.018）；LightGBM `oblivious_hybrid` 14.186/19.616（`branch_free` 15.710/22.282）；XGBoost/LightGBM 的 max k>20 无 `oblivious_scalar` |
| 只读体积或 I-cache 受限 | 体积预算 | `branch_free` | CatBoost 36,508 B、XGBoost 21,396 B、LightGBM 35,332 B；延迟非最低（CatBoost 为最快 7.45x，LightGBM 为 `soa` 2.98x）；无 LUT 且任意深度可用 |
| p99 尾延迟敏感或需跨 CPU 稳定 | 尾延迟要求 | `soa`；CatBoost 选 `oblivious_simd_blend_regroup` | XGBoost p99 Zen3 5.510、AWS 6.926；LightGBM p99 Zen3 5.930、AWS 6.954；CatBoost 最快方法 p99 1.222/1.054 最低 |

`auto` 构建期选型实测（Zen3，E7 深度 6 重跑；`analyze_auto_selection(model)`）：

| 模型 | 静态护栏可行候选 | 构建期微基准选中 | 选中方法 p50/p99 (ns/tree) | 遗憾值 |
|------|------------------|------------------|----------------------------|--------|
| CatBoost | `branch_free`, `soa`, `soa_dedup`, `soa_dedup_blend`, `oblivious_simd`, `oblivious_simd_blend_regroup`, `oblivious_hybrid`, `oblivious_hybrid_blend`, `oblivious_hybrid_blend_regroup`（9 个） | `oblivious_simd_blend_regroup` | 1.122 / 1.242 | 1.000 |
| XGBoost | `branch_free`, `soa`, `oblivious_hybrid`, `oblivious_hybrid_blend`, `oblivious_hybrid_blend_regroup`（5 个） | `soa` | 5.128 / 6.832 | 0.996 |
| LightGBM | `branch_free`, `soa`, `oblivious_hybrid`, `oblivious_hybrid_blend`, `oblivious_hybrid_blend_regroup`（5 个） | `soa` | 5.108 / 7.252 | 1.000 |

关键口径说明：

- **XGBoost `branch_free` 旧值 0.882 ns/tree 已核查更正**：旧基准使用 XGBoost 默认 `min_child_weight=1`，在 469 样本上后期 Hessian 衰减，500 棵树中有 370 棵退化为深度 1 树桩，平均叶数 2.964，实际最大深度仅 5。`branch_free` 实测的是浅树延迟，不能代表深度 6。设 `min_child_weight=0, lambda=0` 后 500 棵树全部深度 6，`branch_free` 为 8.016 ns/tree，SoA 为 5.150 ns/tree。
- **LightGBM 深度修正**：旧配置 `num_leaves=31/63/127` 未设 `max_depth`，实际最大深度 15（437 棵树），因此当时记作“depth 15 无法运行 SoA”。设 `max_depth=6` 后实际最大深度为 6，SoA 可生成并实测 5.110 ns/tree；`oblivious_simd`/`oblivious_simd_blend_regroup` 仍因 max k=23 > 20 不可用，`oblivious_hybrid*` 可用但慢于 SoA。
- **SoA 护栏与自动选型**：`max_depth≤8` 时豁免填充率下限，改为比较补齐后叶数组 `n_trees×2^max_depth×float_bytes ≤ 262,144 B`；深度 6 的三个模型均为 500×64×4=128,000 B，因此 `soa` 进入 `auto` 候选。XGBoost 与 LightGBM 深度 6 的旧护栏遗憾 1.56/2.66 已消除；`最大遗憾 1.006` 仅适用于旧模型配置（XGBoost 默认 `min_child_weight=1` 浅树、LightGBM 未设 `max_depth`）。`max_depth>8` 仍保留填充率≥0.5 护栏。
- 已测方法 Zen3 与 AWS 结果均 `n_gt_1e4=0`；569 测试样本最大绝对误差 8.73e-5、10,000 压力样本 8.50e-5；`if_else` 本地误差 2.55e-6~5.34e-5。完整方法结果、区间与兄弟核重测、AWS AVX2 编译对照、16 通道（树组与跨样本）与 ymm16 对照、E8 可行键修正与阈值编号化见 [docs/OPTIMIZATION_HISTORY_AND_LIMITS.md](docs/OPTIMIZATION_HISTORY_AND_LIMITS.md) 的“深度 6 同口径重测”与“阶段 5C”小节。

跨 CPU 最快方法概览（均取上表各模型同机 p50 最低）：

| 模型 | 本地 Zen3 最快方法 p50（ns/tree） | AWS Ice Lake 最快方法 p50（ns/tree） | 跨 CPU 排序变化 |
|------|-----------------------------------|---------------------------------------|-----------------|
| CatBoost | `oblivious_simd_blend_regroup` 1.122 | `oblivious_simd_blend_regroup` 0.986 | 一致，AWS 快 12.1% |
| XGBoost | `soa` 5.150；`branch_free` 8.016；`oblivious_hybrid_blend` 8.076 | `oblivious_hybrid_blend` 5.252；`branch_free` 5.410；`soa` 6.662 | 反转，Zen3 选 SoA，AWS p50 选 hybrid/blend |
| LightGBM | `soa` 5.110；`oblivious_hybrid` 13.606 | `soa` 6.764；`oblivious_hybrid` 14.236 | 一致，SoA 均快于 oblivious/hybrid |

差异原因：CPU 微架构与执行宽度不同（Ice Lake 支持 AVX-512 与更宽执行端口，Zen3 为 8 通道 AVX2，缓存层级与单核频率不同）；编译器与目标不同（g++ 15.2.0 对 13.3.0，且 `-march=native` 并非所有方法更快）；运行环境不同（本地 128 核共享主机与 schedutil，AWS 2 vCPU 空闲实例与同一物理核 SMT）；模型工作集不同（XGBoost `branch_free` 仅 21,396 B、LightGBM `oblivious_hybrid*` 约 270 KiB，L1i/L2 行为不同）；生成器宽度不同（16 通道在深度 6 模型上不优于 8 通道：CatBoost 慢 1.01x~1.15x，XGBoost/LightGBM 在 0.99x~1.01x 内，`auto` 固定 8 通道）。

方法普适性：预广播 blend 与特征亲和度重分组机制跨 CPU 成立，重分组 blend 操作降幅由模型特征重复度决定（CatBoost 深度 4/6/8/10 为 59.7%/55.7%/55.4%/58.7%，合成特征池 2→32 时为 86.6%→35.8%）。绝对延迟与候选排序依赖目标机，`auto` 在目标机器做构建期微基准选型；XGBoost/LightGBM 深度 6 的 LUT 覆盖率低（XGBoost d6 仅 2/500 棵、LightGBM 18~20/500 棵进入 k≤12 表），`oblivious_simd*` 因 max k>20 不可用。

#### AWS AVX2 编译目标 vs 原生目标

同一 AWS Ice Lake 主机（g++ 15.2.0）用 `-march=haswell -mavx2` 与 `-march=native` 编译同一批 8 通道生成器；每配置 3 次独立重复中位数，全部已测组合 `n_gt_1e4=0`，最大绝对误差与主表一致（1.91e-6~7.80e-5）。`原生/AVX2 p50` <1 表示原生目标更快；不可用方法与主表相同（XGBoost/LightGBM 的 `oblivious_simd`、`oblivious_scalar`、`oblivious_simd_blend_regroup` 因 max k=33/23 > 20）：

| 模型 | 方法 | AWS AVX2 p50/p99 (ns/tree) | AWS 原生 p50/p99 (ns/tree) | 原生/AVX2 p50 |
|------|------|-----------------------------|----------------------------|---------------|
| CatBoost | `branch_free` | 6.246 / 12.420 | 6.218 / 12.356 | 1.00x |
| CatBoost | `soa` | 6.970 / 7.222 | 6.728 / 7.012 | 0.97x |
| CatBoost | `soa_dedup` | 3.216 / 3.280 | 3.224 / 3.276 | 1.00x |
| CatBoost | `soa_dedup_blend` | 2.496 / 2.522 | 2.144 / 2.194 | 0.86x |
| CatBoost | `oblivious_scalar` | 3.198 / 3.220 | 3.200 / 3.216 | 1.00x |
| CatBoost | `oblivious_simd` | 1.946 / 1.972 | 2.144 / 2.174 | 1.10x |
| CatBoost | `oblivious_hybrid` | 1.948 / 1.974 | 2.146 / 2.174 | 1.10x |
| CatBoost | `oblivious_hybrid_blend` | 1.836 / 1.858 | 1.256 / 1.274 | 0.68x |
| CatBoost | `oblivious_simd_blend_regroup` | 1.348 / 1.396 | 0.986 / 1.054 | 0.73x |
| CatBoost | `oblivious_hybrid_blend_regroup` | 1.352 / 1.402 | 0.986 / 1.056 | 0.73x |
| XGBoost | `branch_free` | 5.252 / 15.644 | 5.410 / 15.402 | 1.03x |
| XGBoost | `soa` | 6.728 / 7.614 | 6.662 / 6.926 | 0.99x |
| XGBoost | `soa_dedup` | 8.642 / 8.982 | 8.586 / 8.870 | 0.99x |
| XGBoost | `soa_dedup_blend` | 8.472 / 12.938 | 8.390 / 8.784 | 0.99x |
| XGBoost | `oblivious_hybrid` | 5.296 / 15.762 | 5.306 / 15.500 | 1.00x |
| XGBoost | `oblivious_hybrid_blend` | 5.296 / 15.662 | 5.252 / 15.188 | 0.99x |
| XGBoost | `oblivious_hybrid_blend_regroup` | 5.258 / 15.622 | 5.330 / 15.600 | 1.01x |
| LightGBM | `branch_free` | 14.648 / 20.518 | 14.614 / 20.492 | 1.00x |
| LightGBM | `soa` | 6.862 / 7.104 | 6.764 / 6.954 | 0.99x |
| LightGBM | `soa_dedup` | 8.734 / 8.998 | 8.720 / 9.022 | 1.00x |
| LightGBM | `soa_dedup_blend` | 8.548 / 8.826 | 8.370 / 8.748 | 0.98x |
| LightGBM | `oblivious_hybrid` | 14.414 / 20.520 | 14.236 / 19.554 | 0.99x |
| LightGBM | `oblivious_hybrid_blend` | 14.482 / 20.346 | 14.304 / 20.438 | 0.99x |
| LightGBM | `oblivious_hybrid_blend_regroup` | 14.380 / 19.802 | 14.332 / 19.722 | 1.00x |

原生目标并非所有方法更快：CatBoost `oblivious_simd`/`oblivious_hybrid` 原生慢约 10%，而 blend/regroup 与 `soa_dedup_blend` 原生快 14%~32%。

#### AVX-512 16 通道逐方法对照（AWS Ice Lake）

同一 AWS Ice Lake 主机上对比 8 通道 AVX2 生成器与显式 `target_isa="avx512"` 16 通道生成器（均为 `-march=native`）；仅列受生成器宽度影响的方法，`branch_free`/`soa`/`soa_dedup*`/`oblivious_scalar` 与通道宽度无关不重复列出。每配置 3 次独立重复中位数，全部已测组合 `n_gt_1e4=0`，最大误差 1.91e-6~7.80e-5。`16/8 p50` >1 表示 16 通道更慢：

| 模型 | 方法 | 8 通道 p50/p99 (ns/tree) | 16 通道 p50/p99 (ns/tree) | 16/8 p50 |
|------|------|--------------------------|--------------------------|----------|
| CatBoost | `oblivious_simd` | 2.144 / 2.174 | 2.170 / 2.204 | 1.01x |
| CatBoost | `oblivious_simd_blend_regroup` | 0.986 / 1.054 | 1.138 / 1.202 | 1.15x |
| CatBoost | `oblivious_hybrid_blend_regroup` | 0.986 / 1.056 | 1.138 / 1.200 | 1.15x |
| CatBoost | `oblivious_hybrid_blend` | 1.256 / 1.274 | 1.418 / 1.438 | 1.13x |
| CatBoost | `oblivious_hybrid` | 2.146 / 2.174 | 2.174 / 2.208 | 1.01x |
| XGBoost | `oblivious_hybrid` | 5.306 / 15.500 | 5.284 / 15.398 | 1.00x |
| XGBoost | `oblivious_hybrid_blend` | 5.252 / 15.188 | 5.268 / 15.226 | 1.00x |
| XGBoost | `oblivious_hybrid_blend_regroup` | 5.330 / 15.600 | 5.266 / 15.366 | 0.99x |
| LightGBM | `oblivious_hybrid` | 14.236 / 19.554 | 14.302 / 19.970 | 1.00x |
| LightGBM | `oblivious_hybrid_blend` | 14.304 / 20.438 | 14.384 / 20.134 | 1.01x |
| LightGBM | `oblivious_hybrid_blend_regroup` | 14.332 / 19.722 | 14.468 / 20.666 | 1.01x |

16 通道在 CatBoost 上慢 1.01x~1.15x（500/500 棵全走 LUT，宽度惩罚随 LUT 覆盖树数增加），XGBoost/LightGBM 在 0.99x~1.01x 内（深度 6 LUT 覆盖仅 2~20/500 棵）；因此 `target_isa="auto"` 固定选 8 通道，16 通道仅显式 opt-in。此处“16 通道”指单样本树组宽度（一次处理 16 棵树）；跨样本 16 样本通道（一次处理 16 个样本）的 AWS 补测结果不同：depth 6 批量 ≥16 时慢 7%~11%，depth 10 批量 ≥16 时快 1.42~1.54x，见“多请求部署口径”。

##### 16 树组 ymm（AVX-512VL）vs ymm 8 通道 vs zmm 16 通道

同一 AWS Ice Lake 主机上对 CatBoost `blend_regroup` 方法同机对照三种宽度（每配置 9 次运行 p50/p99，ns/tree；全部 `n_gt_1e4=0`）：

| 模型 | 方法 | ymm8 8 树组 | ymm16 16 树组 | zmm16 16 通道 | 误差（ymm8/ymm16/zmm16） |
|------|------|-------------|---------------|---------------|--------------------------|
| CatBoost | `blend_regroup` | 0.986/1.054 | 0.998/1.066 | 1.140/1.202 | 3.99e-6 / 4.65e-6 / 2.51e-6 |
| XGBoost | `oblivious_hybrid_blend*` | 5.258/15.384 | 5.258/15.284 | 5.266/15.242 | 5.72e-5 / 5.72e-5 / 5.72e-5 |
| LightGBM | `oblivious_hybrid_blend*` | 14.320/19.824 | 14.370/20.060 | 14.408/20.154 | 9.90e-6 / 9.90e-6 / 9.90e-6 |

ymm16 未快于 ymm8（CatBoost 0.998 vs 0.986），三种宽度基本持平；16 树组无效，瓶颈在每树工作量与索引链，`auto` 在 AVX-512 机器上仍选 8 通道 ymm。

##### 重复区间、兄弟核条件与误差扩展

- 两台机器 lscpu：本地 AMD EPYC 7543 `Thread(s) per core=2`、`Core(s) per socket=32`、`Socket(s)=2`；AWS Xeon Platinum 8375C `Thread(s) per core=2`、`Core(s) per socket=1`、`Socket(s)=1`（2 vCPU 为同一物理核）。
- 表 24 Zen3 原表在兄弟核忙占比中位 0~0.101 下测得；兄弟核空闲重测 p99：CatBoost `oblivious_simd_blend_regroup` 1.242、`oblivious_hybrid_blend_regroup` 1.262、`soa` 5.310；`oblivious_scalar` 3.266；XGBoost `soa` 6.112、`branch_free` 18.776、`oblivious_hybrid` 18.936；LightGBM `soa` 5.350、`branch_free` 18.796、`oblivious_hybrid` 20.518。表 25 AWS `oblivious_simd_blend_regroup` 1.044、`soa` 6.850、XGBoost `soa` 6.904、LightGBM `soa` 6.978；AWS 与本地 p99 口径差异已按空闲条件重测。
- 3 次重复区间显示多组 p50 差异小于区间（标注为不可区分）：Zen3 上 CatBoost `oblivious_simd_blend_regroup` 与 `oblivious_hybrid_blend_regroup` 同为 1.122；XGBoost `branch_free`（8.016 [7.974,8.496]）与三个 `oblivious_hybrid*`（8.076~8.316）区间重叠；LightGBM `oblivious_hybrid` 与 `oblivious_hybrid_blend_regroup` 区间重叠；AWS 上 XGBoost 三个 hybrid 变体区间重叠、LightGBM 三个 hybrid 变体区间重叠。完整每格区间表见 docs `OPTIMIZATION_HISTORY_AND_LIMITS.md`“重复区间与兄弟核条件”。
- 误差统计从 100 样本扩到全部 569 测试样本与 10,000 压力样本：569 样本 max 8.73e-5、99.9 分位 8.33e-5；10,000 样本 max 8.50e-5、99.9 分位 7.61e-5；全部 `n_gt_1e4=0`，最坏值为 LightGBM SoA 变体。

##### 混合 k 对照（depth 4 与 depth 6 各 250 棵）

深度 6 CatBoost 全部树 max k=6，`oblivious_simd_blend_regroup` 与 `oblivious_hybrid_blend_regroup` 生成同一份数据表（混合生成器仅多一层子命名空间包装），因此表 24/25 两个方法数值与只读字节相同。构造 500 棵树中 250 棵 k=4、250 棵 k=6 的混合森林后，两条路径才分化：

| 方法 | p50/p99 (ns/tree) | 只读字节 (B) | 569 样本最大误差 |
|------|-------------------|--------------|------------------|
| `oblivious_simd_blend_regroup`（补齐到 k=6） | 1.404/1.524 | 141,636 | 9.03e-6 |
| `oblivious_hybrid_blend_regroup`（按 k 分组不补齐） | 1.262/1.624 | 92,300 | 5.97e-6 |
| `oblivious_hybrid_blend` | 1.584/1.702 | 92,112 | 6.49e-6 |
| `oblivious_hybrid` | 2.706/2.846 | 99,904 | 6.49e-6 |

混合 k 时 hybrid 路径按 k 分组处理，避免小 k 树被补齐到最大 k（本例省 34.8% 只读字节），并因 k=4 组层数更短而 p50 更快；全部树同 k（如 depth 6 CatBoost）时 hybrid 退化为子组包装，两个方法等价。三个模型 soa 只读字节同为 285,760 B 是补齐到 `2^depth` 所致（只由树数与深度决定）；XGBoost `oblivious_hybrid` 与 `oblivious_hybrid_blend` 同为 38,112 B 是混合 k 下 blend 只改特征供给、不改表结构。表 9 S6 的 soa `accum_double` 只读 285,692 B 与表 6 soa 285,760 B 差 68 B；数据表 `fi_d0..5`/`th_d0..5`/`lv` 净字节同为 285,500 B，差值来自编译器生成常量与对齐填充，与原生/交叉产物差 ≤136 B 同属代码生成差异。

##### 其他已排除方向与消融结论

- 消融（CatBoost `blend_regroup` 旧标量叶累加基线 1.122/1.582；gather 成本消融与向量叶累加基线重测已否定旧 LUT 判读，布局方向停止）：索引换常数 0.620（降 44.7%）、LUT 换常数保留 gather 1.062（旧基线降 39.7%，向量叶累加基线 1.002 下为 1.062，高于基线）、特征换常数 0.760（降 32.3%）、去 gather 常量累加 0.640；以 `objdump -d --no-show-raw-insn` 重测基线对象共 4,140 条（向量 3,141 / 非向量 999），旧 5,678/2,537 来自 raw-byte 误计数已纠正；999 条非向量构成：主路径 906（`movslq` 463、`add` 348、`sub` 58、`mov` 28、`movabs` 6、`shl` 2、`xor` 1）、前置 20、收尾 73。当前索引已在向量域累加（`vpor`/`vpand`、无 `vmovmskps` 标量移位）。两层合并索引 1.082 但 p99 2.244 退化，不接入；组间交错 1.122 无收益；LUT gather 三变体 p50 1.162~1.222 均慢于现状，保留现状。
- 向量叶累加已产品化（float32 + SIMD 且 `accum_double=False`）：AVX2 用 `_mm256_i32gather_ps` + `_mm256_add_ps` + `_mm_hadd_ps`，AVX-512 用 `_mm512_i32gather_ps` + `_mm512_add_ps` + `_mm512_reduce_add_ps`；CatBoost 500 树 depth=6 三次重复 p50 1.002/1.002/1.002、p99 1.122、最大绝对误差 1.353e-6、`n_gt_1e4=0`，对象指令 2,447 条（向量 2,357 / 非向量 90，`vgatherdps` 62、`vaddps` 63、`vaddss` 5）；`accum_double=True` 与 double 仍走标量路径。实测 500 条 `vaddss` 分布在多个部分和/目的寄存器（非单条 500 步依赖链）。
- `soa` 路径向量叶累加已产品化（float32 且 `accum_double=False`，`SoaNoPadGenerator`）：每 8 树组一次 `_mm256_i32gather_ps` + `_mm256_add_ps` 累加到向量累加器、末尾一次水平求和，尾部不足 8 树走标量；`accum_double=True` 与 `float_type="double"` 保持标量。Zen3 3 次独立脚本重复中位数：XGBoost 5.148/6.712→4.848/5.510（-5.8%，误差 1.91e-6→7.25e-5）、LightGBM 5.330/6.712→4.890/5.930（-8.3%，误差 7.80e-5→1.62e-5）、CatBoost 5.030/5.370→4.808/5.090（-4.4%，误差 9.95e-6→1.79e-6），全部 `n_gt_1e4=0`；569 样本最大误差 XGBoost 7.63e-5、LightGBM 1.72e-5、CatBoost 1.24e-5。对象总指令 XGBoost 811→798、LightGBM 826→813、CatBoost 811→798，但非向量指令未下降（477→480、491→493、480→482，尾部标量循环新增 `cltq` 14 条），`vaddss` 12→0、`addps` 0→2。
- 标量部分和与 insert 变体均劣于基线（`acc_scalar_partial2/4/lane8` 1.182/1.282/1.242，`acc_vec_insert1/4` 1.202/1.242）；direct broadcast 组合（`acc_gather_direct1/4`）p50 同为 1.002，无额外收益。寄存器常驻预广播 `reg_direct_bcast`（按层 1~2 特征向量临时驻留，16 个 ymm 全占用）p50 1.062、最大误差 3.992e-6、非向量 995（-4）、栈操作数 804→704、总指令 4,258（向量 3,263、`vbroadcastss` 43），单独满足「标量指令下降且 p50<1.122」；与向量叶累加组合无额外 p50 收益，故未接入生成器。
- 局部搜索/ILS 重分组：mean d 2.457→2.320（未达 <2.0 判据）、blend 操作 542→491、p50 1.062，判据未达，贪心重分组已接近局部最优，停止该方向。LUT 跨树交织布局 p50 1.162（>1.122）、误差 3.992e-6 不变；gather 边际成本由基线 1.062−0.640=0.422 降至交织后 1.002−0.640=0.362（降 14.2%，86% 留存），成本主要来自 gather 微码与端口而非缓存行，停止 LUT 布局方向。
- 树组静态统计：16 树组 mean d=3.946（>3.3 阈值）、per-tree blend 1.096；32 树组 mean d=6.467、per-tree blend 0.984，但指令与寄存器压力无收益，不实现。相同结构树对 5,758/124,750=4.62%（<10%）、死层 0/3,000=0%（前提：breast_cancer 全样本、值域有界），不实现。按六层 (feature, threshold) 等价类统计则 500 棵树归并为 281 类（34 个非单例类、最大类 103 棵、贡献 5,253 对、可省 219 棵 43.8% ≥ 5% 判据），已实现 `merge_identical=True` 并入生产生成器：CatBoost 500 树深度 6 实测 p50 0.722 ns/tree（相对 1.002 降 27.9%）、p99 0.882、569 样本最大误差 2.179e-6、10,000 样本 1.609e-6（`n_gt_1e4=0`），对象指令 2,447→1,964、函数字节 18,699→15,443、只读字节 138,688→80,740。Q24 决策翻转 1/1,707,000 且 int32 溢出值 63,277，Q16 翻转 202/1,707,000（trunc 189），不实现。叶值压缩 + popcount rank 不实现（只读 285,760 B 在 L2 内，收益有限），保留为硬预算时备选。
- soa 层数组等价类统计基于三模型 breast_cancer 划分 500 棵树 depth=6。每棵树签名取 6 层特征索引与阈值数组切片拼成的完整元组，含补齐节点与格式化 float32 阈值。单树 571 B，基线只读 285,760 B。CatBoost 归并 281 类（非单例 34、最大类 103），可省 219 棵 = 125,049 B = 43.8%。XGBoost 归并 248 类（62、19），可省 252 棵 = 143,892 B = 50.4%。LightGBM 归并 498 类（2、2），可省 2 棵 = 1,142 B = 0.4%。CatBoost 与 XGBoost 达到 5% 判据，LightGBM 低于判据记为不适用。soa 当前不走 `merge_identical`，本次只统计不实现原型。
- 指令构成与 CSE 缺口（round7）：新基线对象共 2,447 条（向量 2,357 / 非向量 90），最大单项 `vmovaps` 689、`vblendvps` 538、`vpand` 285、`vcmpgtps` 281、`vpor` 258、`vaddps` 63、`vmovdqa` 62、`vgatherdps` 62。62 组×6 层=372 个源组层，但 GCC 对相同 8-lane (feature, threshold) 向量做 CSE：唯一比较键 281（另 1 条 `vcmpeqps` 全 1 掩码）、唯一 (比较,层位) 按位与 285（4 层共享比较键但层位不同）、可达唯一 OR 258（`0|x` 折叠与公共部分 OR 复用）、`vpaddd` 58（相同完整索引 CSE，62 次 gather 共用）。缺口来自编译期 CSE，不是部分组层数不足或被跳过（生成器对全部 62 组各生成 6 层）。
- 四消融新基线重测（round7，基线 1.002/1.122、2,447 指令）：索引换常数 0.720（Δ−0.282，−28.1%，486 指令）；特征向量换常数 0.800（Δ−0.202，−20.2%，1,890 指令）；LUT 值换常数保留 gather 1.062（Δ+0.060，2,671 指令）；去掉 gather 改常量累加 0.640（Δ−0.362，−36.1%，2,135 指令）。新基线下最大单项仍为叶 gather 链（36.1%），索引链 28.1%、特征供给 20.2%。
- 内层循环代码字节与部分展开（round7）：生产内层展开区 18,143 B / 2,318 指令（整个 predict 18,699 B / 2,447 指令），占 32 KiB L1i 的 55.4%；改为表驱动通用循环体按 1/2/4 组展开（循环体 228/468/959 B，函数 807/1,047/1,885 B，173/213/360 指令）后 p50 为 3.126/3.106/3.006 ns/tree、p99 3.728/4.188/3.486，误差 1.353e-6 且 `n_gt_1e4=0`；代码体积缩小约 10~23 倍反而慢 3 倍，展开 1→4 仅改善 3.8%，说明 L1i 不是当前瓶颈，保留全展开专用组块。
- 32 树组 AVX2 原型（round7，16 组×4 个 8-lane 子向量）：p50/p99 1.082/1.302（高于当前生产 1.002，旧判据 1.122 低 3.6%）、max_abs_err 1.529e-6（`n_gt_1e4=0`）、对象指令 2,500（2,447→2,500）、函数字节 19,975、只读字节 141,376、栈操作数 966、ymm 16/最大 15；AVX2 下 32 树组仍需每子向量一次 gather（16×4=64 次，多于 62 次），子向量 blend 609 次（1.218/树，高于 8 树组 538 次/1.084），per-tree blend 下降被 4 路子向量与寄存器/指令压力抵消，判据 p50<1.002 未达，不实现并停止该方向。
- 阈值编号化（SoA 节点 5 B→2 B）：每层建全局条件表、节点存 uint16 条件号，`.rodata` 降 26.8%~31.5%（285,760→195,872 / 196,720 / 209,056 B），但 p50 延迟升 19.8%~22.7%（CatBoost 5.030/5.972→6.172/6.952、XGBoost 5.170/6.992→6.192/8.436、LightGBM 5.130/5.350→6.252/6.412 ns/tree），误差不变、`n_gt_1e4=0`；瓶颈在依赖链与条件号间接寻址，不采用。原预测“约 150 KB、2.7 ns/tree”未成立（实际 195,872~209,056 B、6.172~6.252 ns/tree）。
- E8 完美哈希边界修正：同一特征多个阈值冲突会使部分 mask 不可达，可行键可少于 2^k；但非对称树可行键仍远大于叶数 L（深度 6 全树 feasible/叶：XGBoost 35,245.9x、LightGBM 3,698.4x；k≤20/12 子集 2,024.3x / 125.8x），CHD/PTHash 不能降到 O(L)。CatBoost 对称树可行键仅省 16.1%（32,000→26,834），CHD 下界 214,672 B 超过 dense 值表 128,000 B，PTHash 下界 120,753 B 仅省约 5.7% 且增加间接查表；保留 k≤12 dense、k>12 packed 分界。

#### blend_regroup 特征亲和度普适性

`tools/evaluate_blend_regroup.py` 在统一 breast_cancer 划分上统计每个 8 树组各层 distinct 特征数（d 均值）与期望 blend 操作数（每组每层 `d-1` 之和；尾部不足 8 树的组不计；LUT cutoff k≤12 与生产 hybrid 一致）。覆盖 CatBoost 深度 4/6/8/10、XGBoost max_depth 4/6/8、LightGBM max_depth=6 num_leaves 15/31/63 与合成 CatBoost depth=6 特征池 2~32：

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

收益来自树间特征重复，与特征池大小单调相关：合成池 2→32 降幅 86.6%→35.8%；CatBoost 真实模型 55.4%~59.7%；XGBoost/LightGBM 深度 6 LUT 覆盖低（2~20/500 棵）降幅 0~17.0%。重排只改变 float32 求和顺序，不改变 LUT 大小，只减少 blend 指令与数 KB 代码常量；收益仅限 SIMD+float32 的 blend 路径，要求逐位一致时选原顺序方法。

复现命令（在项目根目录执行；`--cpu` 选空闲物理核）：

```bash
# 深度 6 全方法基准（含 if_else；Zen3 口径）
python3 tools/benchmark_variants.py \
  --models catboost,xgboost,lightgbm_d6 \
  --cpu 55 \
  --output .var/bench/results-depth6-zen3.json

# AWS Ice Lake 同机 AVX2 编译目标对照
python3 tools/benchmark_variants.py \
  --models catboost,xgboost,lightgbm_d6 \
  --flags "-std=c++17 -O3 -march=haswell -mavx2 -fno-omit-frame-pointer" \
  --output .var/bench/results-aws-avx2.json

# auto 构建期选型（需模型依赖与 g++）
python3 - <<'PY'
import treemodel2cpp
from tools.benchmark_variants import build_models

for name, (model, _, _) in build_models(["catboost", "xgboost", "lightgbm_d6"]).items():
    plan = treemodel2cpp.analyze_auto_selection(model)
    print(name, plan.method, plan.reason)
PY

# blend_regroup 亲和度普适性
python3 tools/evaluate_blend_regroup.py \
  --models catboost,xgboost,lightgbm \
  --output .var/regroup/universality-depth6-results.json
```

16 通道：在支持 AVX-512 的目标机上显式 `target_isa="avx512"` 生成头文件，并按同一 harness 与计时口径与 8 通道对照（本次用 `.var/depth6_aws/remote_bench16.py` 实验脚本，运行时不入库）。

#### 测试覆盖与局限

覆盖范围：

- 模型与场景：CatBoost/XGBoost/LightGBM 各 500 棵树深度 6；CatBoost 深度 4/6/8/10、XGBoost 深度 4/6/8、LightGBM depth=6 num_leaves 15/31/63；合成 CatBoost 特征池 2~32。
- 方法：表 24/25 覆盖 10 个深度 6 单样本可用方法（CatBoost；XGBoost 与 LightGBM 各 7 个），另含 `if_else` 与 `auto` 构建期选型；覆盖 SIMD/标量、LUT/hybrid、blend/regroup、SoA/dedup；SoA 向量叶累加由 `tests/test_soa_vector_leaf.py` 覆盖 8/9/12/17 树（含尾部标量）、strict_lt、base_score、gather 指令形态、`accum_double` 与 double 标量保持；跨样本 `cross_sample_simd` 覆盖 AVX2/AVX-512 生成、混合深度、比较语义、base_score、尾样本与 `.so` 批量 C ABI。
- 硬件与编译：Zen3（AVX2，g++ 13.3.0）与 Ice Lake 2 vCPU（g++ 15.2.0，AVX2 编译/原生/AVX-512 16 通道，含跨样本 16 样本通道）；每个配置报告 p50/p99、`.rodata`、最大绝对误差与 `n_gt_1e4`。
- 正确性：已测组合 `n_gt_1e4=0`；569 测试样本 max 8.73e-5、99.9 分位 8.33e-5，10,000 压力样本 max 8.50e-5、99.9 分位 7.61e-5；`accum_double=True` 误差 8.44e-8。单元测试覆盖与通过状态以 `pytest tests/` 及 CI 实测为准（不同模型库版本的可运行用例数不同，本文不写死数量）。

| 局限/阻塞项 | 当前边界 | 解锁判据或说明 |
|-------------|----------|----------------|
| perf 硬件计数器（BLOCKED） | 本机 `perf_event_paranoid=4`；AWS root 设为 `-1` 后 Nitro 仍报 `No supported events`，无 CPU PMU | 使用 bare-metal 或暴露 CPU PMU 的实例/权限；解锁后采集 cycles/instructions/cache-misses 并与工作集推断交叉验证 |
| performance 调频 / 本机关闭 SMT（BLOCKED） | 本机 `scaling_governor` 与 `smt/control` 不可写；AWS SMT 开关差异 <1% | 本机需 root/运维授权；AWS 结果不外推其他机器 |
| 非 x86-64 架构 | 仅测 x86-64 AVX2/AVX-512，未测 ARM/NEON 等 | 新增架构需在目标机重跑同口径基准，不能外推当前延迟 |
| float64 延迟表 | 主表均为 float32；`accum_double=True` 有正确性与历史性能数据（p50 约 +5%~10%） | 需要 float64 延迟结论时在目标机同口径复测 |
| `if_else` 的 AWS 数据 | 仅本地 Zen3 补充实测，AWS 未测 | 如需跨 CPU 对照，在目标机按同 harness 补测 |
| 跨样本 16 样本通道 | 已产品化为 `method="cross_sample_simd"` + `predict_batch_cols`；AWS Ice Lake 1000 树合成模型实测 depth 6 批量 ≥16 时比 8 样本慢 7%~11%，depth 10 批量 ≥16 时快 1.42~1.54x；depth 8/12 中间拐点数据 BLOCKED（AWS 实例已关机且本机无 AVX-512；本地 `-mavx512f -mavx512vl` 语法/ISA 编译校验通过，性能未测） | 默认 8 通道 AVX2；16 通道显式 `target_isa="avx512"`，depth≥10 且批量 ≥16 为暂定建议，待补测 depth 8/12 后按判据更新；`auto` 不启用跨样本方法 |
| `auto` 选型结果 | 依赖目标机构建期微基准，表中为 Zen3 实测 | 目标机直接运行 `auto` 即按该机重选，不写死全局最快方法 |
| 旧矩阵口径 | SoA/branch_free 矩阵为早期合成满二叉树口径（`N_FEATURES=100, N_SAMPLES=100, N_RUNS=3, N_ITER=5000`） | 仅展示树数/深度趋势，不与上方真实模型深度 6 表混比 |

历史基准结果与当前机器复测差异见 [docs/MACHINE_TEST_REPORT.md](docs/MACHINE_TEST_REPORT.md)。

测试配置: N_FEATURES=100, N_SAMPLES=100, N_RUNS=3, N_ITER=5000, baseline-corrected

### SoA 性能矩阵 (ns/tree)

编译选项: `-std=c++17 -O3 -march=native -mavx2`

| Trees | d=5 | d=6 | d=7 | d=8 | d=9 | d=10 |
|-------|------|------|------|------|------|-------|
| 100 | 3.92 | 9.69 | 10.43 | 9.03 | 12.90 | 11.66 |
| 500 | **3.78** | 5.40 | 6.73 | 7.58 | 10.00 | 12.19 |
| 1000 | 4.26 | 5.68 | 6.74 | 9.71 | 14.97 | 17.77 |
| 2000 | 7.04 | 6.54 | 9.87 | 13.05 | 12.92 | 14.30 |
| 5000 | 4.44 | 6.30 | 8.67 | 10.06 | 14.99 | 20.16 |

### branch_free 性能矩阵 (ns/tree)

编译选项: `-std=c++17 -Os`

| Trees | d=5 | d=6 | d=7 | d=8 | d=9 | d=10 |
|-------|------|------|------|------|------|-------|
| 100 | **5.98** | **5.29** | 13.60 | 10.52 | 21.95 | 19.97 |
| 500 | 14.77 | 22.40 | 26.52 | 37.44 | 47.02 | 56.75 |
| 1000 | 20.70 | 35.33 | 38.43 | 51.87 | 58.55 | 62.00 |
| 2000 | 28.40 | 38.12 | 47.20 | 54.09 | 59.20 | 60.03 |
| 5000 | 29.46 | 38.50 | 43.78 | 53.23 | 64.68 | 62.41 |

### 为什么 500 trees 比 100 trees 单树推理更快?

以 SoA depth=6 为例: 500 trees (5.40 ns/tree) 比 100 trees (9.69 ns/tree) 快 44%。

| 因素 | 100 trees | 500 trees | 影响 |
|------|-----------|-----------|------|
| SIMD 尾组浪费 | ~4% (12×8+1×4) | ~0.8% (62×8+1×4) | ~3% |
| 循环开销分摊 | /100 | /500 | ~5-10% |
| CPU 流水线效率 | 低 (13次内层迭代) | 高 (63次内层迭代) | ~20-30% |
| 数据预取效率 | 弱 (小数据块) | 强 (大数据块) | ~5-10% |

**SIMD 尾组浪费**: AVX2 8-tree 并行，100 trees 最后 1 组只有 4 棵树，浪费 50% SIMD lane；500 trees 浪费仅 0.8%。

**循环开销分摊**: Depth-pass 外层循环有固定开销（加载 nodes、边界检查、叶子累加），不随树数增长，500 trees 分摊后更低。

**CPU 流水线**: 内层 SIMD 循环 100 trees 仅 13 次迭代，流水线刚热就结束；500 trees 63 次迭代，充分饱和。

**数据预取**: SoA depth-major 布局同 depth 数据连续存储，500 trees 数据块更大，硬件预取器更高效。

### 树数量 vs Cache

| Trees | branch_free I-cache | soa D-cache | 胜者 |
|-------|--------------------|-------------|------|
| 100 | 84 KB | 56 KB | branch_free |
| 500 | 420 KB | 279 KB | branch_free |
| 1000 | 838 KB | 558 KB | **soa** |
| 2000 | 1676 KB | 1116 KB | **soa** |

soa I-cache 恒定 ~3KB 永驻 L1i；branch_free I-cache 随树数量线性增长，T>610 时溢出 L2 (512KB)。

### 容器性能 (补充)

测试配置: SoA depth=6, 100 trees, 2000 samples, float

| 存储类型 | ns/sample | ns/tree | 结论 |
|----------|-----------|---------|------|
| `float*` | 471 | 4.71 | 等价 |
| `std::vector<float>` | 470 | 4.70 | **推荐** (内存安全) |
| `std::array<float,N>` | 471-807 | 4.71-8.07 | 不推荐 (编译器优化不稳定) |

容器类型对推理性能无影响 (<1%)，推荐使用 `std::vector<float>`。

## 命令行参数

```
python3 model2so.py --modelpath MODEL --savepath OUTPUT.so [OPTIONS]

必填:
  --modelpath PATH     模型文件路径 (joblib/pickle 格式)
  --savepath PATH      输出 .so 路径

可选:
  --method METHOD      实现方法: auto (默认), soa, branch_free, oblivious_* 等
  --compiler PATH      g++ 路径 (默认: g++)
  --std STANDARD       C++ 标准: c++14, c++17, c++20, c++23 (默认: 自动检测最高)
  --float_type TYPE    浮点类型: float (默认), double
  --extra_flags FLAGS  额外编译器参数
  --target_isa ISA     目标 CPU 指令集: auto (默认), avx2, avx512, scalar
```

## Python API

### build_so()

将模型编译为零依赖 .so，导出纯 C ABI：`extern "C" float predict(float* fv)`

```python
treemodel2cpp.build_so(
    model,                  # 模型对象
    save_path="model.so",   # 输出 .so 路径
    method="auto",          # auto/soa/soa_dedup/soa_dedup_blend/branch_free/oblivious_scalar/oblivious_simd/oblivious_hybrid/oblivious_hybrid_blend/oblivious_simd_blend_regroup/oblivious_hybrid_blend_regroup/cross_sample_simd
    float_type="float",     # "float" 或 "double"
    compiler="g++",         # g++ 路径
    std=None,               # C++ 标准 (None=自动检测)
    extra_flags=None,       # 额外编译参数
    accum_double=False,     # 叶值累加用 double（返回仍为 float_type）
    target_isa="auto",      # auto/avx2/avx512/scalar，自动选生成器与编译 flags
    merge_identical=True,   # 合并相同分裂结构的 oblivious 树（叶值相加）
)
```

### gen_header()

```python
treemodel2cpp.gen_header(
    model,                  # 模型对象
    save_path="model.hpp",  # 输出头文件路径
    namespace=None,         # C++ 命名空间
    cstyle=False,           # True 生成 C 代码
    float_type="float",     # "float" 或 "double"
    method="auto",          # 同上
    group_size=None,        # branch_free 分组大小 (None=自动)
    accum_double=False,     # 叶值累加用 double，predict 返回 double（不支持 cstyle=True）
    target_isa="auto",      # auto/avx2/avx512/scalar
    merge_identical=True,   # 合并相同分裂结构的 oblivious 树（叶值相加）
)
```

## .so 依赖

```
$ ldd model.so
    statically linked
```

静态链接 libstdc++ 和 libgcc，仅依赖 libc.so，可在任意 Linux 系统上运行。

## 参数与生成方法对照

`method` 的全部可选值及对应生成代码（详细约束与 `target_isa` 组合见 [docs/ADVANCED_METHODS.md](docs/ADVANCED_METHODS.md)）：

| 参数 | 生成代码/含义 | 适用场景与约束 |
|------|---------------|----------------|
| `method="auto"` | 生成可行候选并在目标机编译计时后选最快者 | SIMD 目标 + float32 时纳入 oblivious/soa 候选；SoA 在 `max_depth≤8` 按补齐后叶数组 ≤ 预算、`>8` 按填充率≥0.5；默认 8 通道，显式 `target_isa="avx512"` 时 16 通道 |
| `method="soa"` | Depth-major SoA + 多树 SIMD 遍历 | float32 + SIMD；较大模型、`depth<=12`、填充率高的森林 |
| `method="branch_free"` | 三元表达式逐树计算 | 任意模型；无 LUT，`auto` 兜底 |
| `method="if_else"` | 逐树 `if-else` 分支 | 小模型或需直接核对生成代码 |
| `method="oblivious_scalar"` | 逐树 LUT 标量查表 | 对称树/低 k 树，不依赖 SIMD |
| `method="oblivious_simd"` | 同 k 或 padded 预算内 LUT + 多树 SIMD 查表 | float32 + SIMD；8/16 通道随 `target_isa`；混合 k 可能补齐 LUT |
| `method="oblivious_hybrid"` | 按 k 分组 LUT + `branch_free` 剩余树 | k 混合森林，按 k 分组不补齐 |
| `method="oblivious_hybrid_blend"` | `oblivious_hybrid` + 预广播特征 + 静态 mask blend | float32 + SIMD；blend 替代 gather/标量装载 |
| `method="oblivious_simd_blend_regroup"` | `oblivious_simd` + blend + 特征亲和度重排树组 | float32 + SIMD；减少 blend 次数，误差仍在容差内 |
| `method="oblivious_hybrid_blend_regroup"` | `oblivious_hybrid` + 每个 k 组内 blend + 亲和度重排 | float32 + SIMD；适合 k 混合森林 |
| `method="soa_dedup"` | SoA + 层内重复条件去重，单条件层广播 | float32 + AVX2，`depth<=12`，去重判据与预算满足 |
| `method="soa_dedup_blend"` | `soa_dedup` + 可广播层预广播静态 blend | 高对称/高去重森林（CatBoost、部分 XGBoost） |
| `method="cross_sample_simd"` | 跨样本批量 SIMD：列主序 `predict_batch_cols`，AVX2 8 样本 / AVX-512 16 样本通道 | float32 + SIMD；显式 opt-in，不进入 `auto`；16 通道需 `target_isa="avx512"`，depth≥10 且批量≥16 暂定有收益（depth 8/12 待补测） |

`soa`、`oblivious_simd*`、`oblivious_hybrid_blend*`、`soa_dedup*`、`cross_sample_simd` 需要 SIMD 目标与 float32，`target_isa="scalar"` 或 `float_type="double"` 显式调用会报错（`cross_sample_simd` 也不支持 `accum_double=True` 与 `cstyle=True`）。其余生成参数：`float_type="float"|"double"`（double 禁用 SIMD LUT）；`accum_double=True`（叶值存储不变，累加与 C++ `predict` 返回 double，`build_so` 最终单次舍入到 `float_type`，不支持 `cstyle=True`）；`group_size=None|0|正整数`（`branch_free`/`if_else` 每函数树数，`0` 不分组）；`merge_identical=True|False`（默认 `True`，oblivious 生成器合并各层特征索引与阈值完全相同的树并逐项相加叶值表，只改变 float32 求和顺序；`False` 保留原始树数，适用于需要逐位一致或核对逐树生成的场景）。显式 `method` 直接生成对应方法，`auto` 才执行构建期微基准。

## 发布与一致性门禁

发布通过命令行手动执行，不自动上传 PyPI（本地 post-commit 仅构建 wheel 并发布到 `/opt/lib/site-packages/`）：

```bash
# 1) 校验版本/方法/ISA/文档/发布链一致性（也由 pre-commit、commit-hook 调用）
python3 scripts/check_release_consistency.py

# 2) 构建 sdist+wheel、校验归档内容并运行 twine check（产物在 .var/dist/）
python3 scripts/release.py build

# 3) 需要手动上传 PyPI 时（当前不自动执行）：
TWINE_USERNAME=__token__ TWINE_PASSWORD=<pypi-token> python3 scripts/release.py publish
```

- `scripts/post-commit-hook.sh` 保持原有行为：构建 wheel、安装到 `/opt/lib/site-packages/`，不自动上传 PyPI。
- `scripts/release.py` 在构建与上传前都会运行 `release_consistency`，保证 `pyproject.toml` 版本、`__version__`、方法/ISA 列表、CLI choices、README/docs 方法表、测试计数口径及发布链配置一致。

## 版本兼容性

| 模型库 | 版本 | 状态 |
|--------|------|------|
| LightGBM | 4.x | ✅ |
| XGBoost | 2.x / 3.0.x | ✅ |
| CatBoost | 1.2.x | ✅ |

## 已知缺陷与临时使用限制（0.3.0）

> 依据 2026-12-26 独立测试与 2026-12-30 QA 复测（均针对 0.3.0）。当前为低优先级，暂未修改实现；修复前请遵守以下临时使用限制。复测细节见 `docs/INDEPENDENT_TEST_REPORT.md`。

### 静默错误（必须遵守临时限制）

| 问题 | 触发条件 / 受影响场景 | 0.3.0 临时使用限制 |
|------|------------------------|---------------------|
| 多共享库同进程符号冲突 | 同一进程加载多个由本库生成的 `.so`，只要其中方法生成函数内静态叶表 `glv`（`oblivious_simd`、`oblivious_simd_blend_regroup`、`oblivious_hybrid`、`oblivious_hybrid_blend`、`oblivious_hybrid_blend_regroup`）；后加载库静默读取先加载库的叶表 | 每个进程只加载一个生成的 `.so`；多模型部署使用独立进程/worker 隔离，不要在单进程 `dlopen`/`ctypes` 多个生成的 `.so` |
| 三框架缺失值（NaN）路由错误 | 模型训练使用含 NaN 特征（LightGBM `decision_type`/`default_left`、XGBoost 节点 `missing`、CatBoost `nan_value_treatment`），且预测输入在分裂特征含 NaN；解析器未保留缺失方向元数据，全部生成方法均受影响 | 推理输入必须保证 NaN-free（在入口显式检测并拒绝/标记 NaN，fail-closed）；训练含 NaN 或推理可能收到 NaN 时不得使用 0.3.0 生成的预测器 |
| LightGBM / CatBoost 类别特征 | 模型使用类别特征（LightGBM 类别分裂被当数值阈值；CatBoost 类别模型输出退化为偏置值） | 仅转换和使用纯数值特征模型；含类别特征的模型在修复前不得上线 |
| CatBoost `scale_and_bias` | `scale_and_bias` 的 `scale != 1`（只应用 bias，忽略 scale） | 不使用自定义 `scale` 的 CatBoost 模型；如业务需要缩放，先在模型外处理并重新验证 |
| LightGBM 多分类 / CatBoost 多分类 | 多分类模型（LightGBM 输出标量等于各类 margin 之和；CatBoost 解析报 `split_feature has 7, expected 23`） | 仅使用回归与二分类模型；LightGBM 多分类在 0.3.0 会静默错误，禁止直接使用 |
| LightGBM `linear_tree=True` | 线性叶模型（忽略 `leaf_coeff`/`leaf_const`） | 不使用 `linear_tree=True` 训练的 LightGBM 模型 |

### 显式报错 / 边界限制

- CatBoost 非 oblivious 生长策略（`Lossguide` / `Depthwise`）当前不支持，转换报 `No trees found in model.`（未说明仅支持对称树）。
- 单叶常数树（零深度）使用 `soa` 方法生成 `.so` 编译失败；改用 `branch_free` / `if_else` / `oblivious_scalar` 可工作。
- C++ 头文件 `predict_batch(std::vector, n_samples=0, ...)` 向量重载在 `-O0` 下整数除零（SIGFPE）；调用方须保证 `n_samples >= 1`（空批量返回前显式判断）。
- XGBoost 多分类/多输出按预期显式 `ValueError` 拒绝（错误信息可读性待改进）。

### 修复与 QA 复验安排

- 当前为低优先级，不立即修改实现；后续优先处理静默错误项（多库符号冲突、NaN 路由），再处理类别特征/缩放/多分类/线性树及其余边界问题。
- 任一修复发布新版本后，由 QA 按同一 128 例套件（3 次重复）复验：15 条失败/报错用例应转为 PASS 或 REJECT_PASS；多库双向加载误差 ≤ 1e-4；`nm -D` 确认生成 `.so` 无 `STB_GNU_UNIQUE`（`u`）符号；三框架 NaN 用例误差 ≤ 1e-4 且 `n_gt_tol=0`；全量 128 例回归通过。复验结果回写 QA 报告与本项目 Notion 页面后闭环。