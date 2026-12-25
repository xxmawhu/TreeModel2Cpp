# treemodel2cpp

将 LightGBM/XGBoost/CatBoost 树模型编译为 **零依赖 .so 共享库**，提供 C API `float predict(float* fv)`。

发行名与导入包均为 `treemodel2cpp`。

## 功能特性

- 一行代码将模型编译为 .so，可被任何语言通过 ctypes/dlopen/FFI 调用
- 零 libstdc++ 依赖 (`-static-libstdc++ -static-libgcc`)
- 自动检测 g++ 支持的最高 C++ 标准
- 精度: float32 输出与 Python 框架最大绝对误差典型 1e-6~1e-4（深度 6 实测 1.91e-6~7.80e-5），实测模型全部样本 `n_gt_1e4=0`；`accum_double=True` 可降至 8.44e-8（剩余来自叶值 float32 存储）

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
2. **SoA 护栏**：SIMD 目标且 float32、`max_depth ≤ 12`、填充率 `总叶数/(树数×2^max_depth) ≥ 0.5`、预估只读字节 ≤ 预算 → `soa`
3. **层去重护栏**：`d1_share ≥ 0.5` 或（填充率 ≥ 0.5 且对称度 ≥ 0.8），`max_depth ≤ 12`、float32、AVX2，且预估 dedup 字节 ≤ 预算 → `soa_dedup`（AVX2 再加 `soa_dedup_blend`）
4. `branch_free` 恒可用；`auto` 编译并计时可行候选后选择最快者

调用 `treemodel2cpp.analyze_auto_selection(model)` 可读取 `k_histogram`、`lut_memory_bytes`、`padded_simd_lut_bytes`、`fill_rate`、`estimated_soa_bytes`、`dedup_eligible`、`d1_share`、`symmetry_score`、`estimated_dedup_bytes` 与选型 `reason`。

### 目标 CPU 参数 (`target_isa`)

`gen_header`、`build_so`、`select_method`、`analyze_auto_selection` 都接受一个简单的 `target_isa` 参数，自动决定支持的算子集、生成器 lane 宽度与编译 flags：

| `target_isa` | 生成行为 | 编译 flags |
|--------------|----------|------------|
| `"auto"`（默认） | 读取 `/proc/cpuinfo`：有 AVX2 用 8 通道、否则标量；`-march=native` 让 Ice Lake 等自动使用 EVEX blend 降级 | 对应 ISA |
| `"avx2"` | 8 通道 AVX2 intrinsics（`__m256`） | `-mavx2` |
| `"avx512"` | 显式 16 通道 AVX-512F intrinsics（`__m512`，仅 float32） | `-mavx512f -mavx512vl` |
| `"scalar"` | auto 不选 SIMD LUT 方法；显式指定 SIMD 方法报错 | 无 SIMD 强制 flags |

`auto` 在 AVX-512 机器上仍选 8 通道生成器：AWS Ice Lake 深度 6 实测 16 通道不优于 8 通道（CatBoost 慢 1.01x~1.15x，如 `blend_regroup` 1.138 vs 0.986 ns/tree；XGBoost 与 LightGBM 在 0.99x~1.01x 内），而 `-march=native` 仍可把 AVX2 源码的 blend 编译为 EVEX 指令。需要 16 通道时显式传 `target_isa="avx512"`。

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
| 批量预测 | `predict_batch(const float*, size_t n_samples, size_t n_features, float* results, int n_threads=0)` | 多样本并行 (OpenMP) |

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

### 典型对比测试：500 棵树、深度 6（CatBoost / XGBoost / LightGBM）

统一口径：sklearn `breast_cancer`（30 特征，469 训练 / 100 测试，`random_state=42, stratify=y`），同一台机器、同一组编译 flags、同一次基准中生成三个深度 6 模型并测试全部生产方法。硬件为 AMD EPYC 7543（Zen3，无 AVX-512），g++ 13.3.0，`-std=c++17 -O3 -march=native -mavx2 -fno-omit-frame-pointer`，`taskset` 绑定空闲物理核；每方法 3 次独立重复中位数，每次 2000 轮 × 100 样本，预热 200 轮，报告 p50/p99（ns/tree）。全部方法 `n_gt_1e4=0`，最大绝对误差 1.91e-6~7.80e-5。

模型配置与实测结构：

| 模型 | 训练参数 | 实际结构与填充率 |
|------|----------|------------------|
| CatBoost | `iterations=500, depth=6, learning_rate=0.1, random_seed=42` | 500 棵深度 6（k=6），平均叶数 64.0，fill=1.000 |
| XGBoost | `num_boost_round=500, max_depth=6, eta=0.1, seed=42, min_child_weight=0, lambda=0` | 500 棵深度 6，平均叶数 23.27，fill=0.364，max k=33 |
| LightGBM | `num_boost_round=500, max_depth=6, num_leaves=64, min_child_samples=20, min_sum_hessian_in_leaf=0, min_split_gain=0` | 499 棵深度 6 + 1 棵深度 5，平均叶数 17.82，fill=0.279，max k=23 |

全部生产方法详细对比（含 `if_else`；`if_else` 用于小模型或核对生成代码，不参与 `auto` 候选，其 AWS 列未测；`auto` 为选型入口，构建期实测结果另见下表）。Zen3 列为本地实测（`if_else` 为同机同 flags 补充实测），AWS 列为同一模型在 Ice Lake 2 vCPU 空闲实例上 g++ 15.2.0 `-march=native` 的实测；`Zen3 相对最快` 为该模型内 p50 与该模型 Zen3 最快 p50 的比值：

| 模型 | 方法 | Zen3 p50/p99 (ns/tree) | AWS 原生 p50/p99 (ns/tree) | Zen3 相对最快 | `.rodata` (B) | 最大绝对误差 |
|------|------|------------------------|----------------------------|---------------|---------------|--------------|
| CatBoost | `branch_free` | 8.356 / 14.486 | 6.218 / 12.356 | 7.45x | 36,508 | 2.55e-06 |
| CatBoost | `if_else` | 10.500 / 17.774 | — | 9.36x | 73,784 | 2.55e-06 |
| CatBoost | `soa` | 5.090 / 5.632 | 6.728 / 7.012 | 4.54x | 285,760 | 9.95e-06 |
| CatBoost | `soa_dedup` | 2.546 / 2.704 | 3.224 / 3.276 | 2.27x | 143,308 | 9.95e-06 |
| CatBoost | `soa_dedup_blend` | 2.384 / 2.504 | 2.144 / 2.194 | 2.12x | 141,968 | 9.95e-06 |
| CatBoost | `oblivious_simd` | 3.146 / 3.326 | 2.144 / 2.174 | 2.80x | 151,872 | 2.79e-06 |
| CatBoost | `oblivious_scalar` | 3.126 / 3.266 | 3.200 / 3.216 | 2.79x | 152,000 | 9.95e-06 |
| CatBoost | `oblivious_hybrid` | 3.164 / 3.326 | 2.146 / 2.174 | 2.82x | 151,872 | 2.79e-06 |
| CatBoost | `oblivious_hybrid_blend` | 1.482 / 1.584 | 1.256 / 1.274 | 1.32x | 141,920 | 2.79e-06 |
| CatBoost | `oblivious_simd_blend_regroup` | 1.122 / 1.222 | 0.986 / 1.054 | 1.00x | 138,656 | 3.99e-06 |
| CatBoost | `oblivious_hybrid_blend_regroup` | 1.122 / 1.222 | 0.986 / 1.056 | 1.00x | 138,656 | 3.99e-06 |
| XGBoost | `branch_free` | 8.016 / 18.554 | 5.410 / 15.402 | 1.56x | 21,396 | 5.34e-05 |
| XGBoost | `if_else` | 9.638 / 18.174 | — | 1.87x | 22,672 | 5.34e-05 |
| XGBoost | `soa` | 5.150 / 5.950 | 6.662 / 6.926 | 1.00x | 285,760 | 1.91e-06 |
| XGBoost | `soa_dedup` | 6.914 / 7.074 | 8.586 / 8.870 | 1.34x | 233,552 | 1.91e-06 |
| XGBoost | `soa_dedup_blend` | 6.614 / 6.774 | 8.390 / 8.784 | 1.28x | 232,944 | 1.91e-06 |
| XGBoost | `oblivious_simd` | 不可用（max k=33 > 20） | — | — | — | — |
| XGBoost | `oblivious_scalar` | 不可用（max k=33 > 20） | — | — | — | — |
| XGBoost | `oblivious_hybrid` | 8.316 / 19.476 | 5.306 / 15.500 | 1.61x | 38,112 | 5.72e-05 |
| XGBoost | `oblivious_hybrid_blend` | 8.076 / 19.136 | 5.252 / 15.188 | 1.57x | 38,112 | 5.72e-05 |
| XGBoost | `oblivious_simd_blend_regroup` | 不可用（max k=33 > 20） | — | — | — | — |
| XGBoost | `oblivious_hybrid_blend_regroup` | 8.096 / 19.036 | 5.330 / 15.600 | 1.57x | 38,112 | 5.72e-05 |
| LightGBM | `branch_free` | 14.546 / 19.236 | 14.614 / 20.492 | 2.85x | 35,332 | 1.10e-05 |
| LightGBM | `if_else` | 17.872 / 24.806 | — | 3.50x | 40,312 | 1.10e-05 |
| LightGBM | `soa` | 5.110 / 6.212 | 6.764 / 6.954 | 1.00x | 285,760 | 7.80e-05 |
| LightGBM | `soa_dedup` | 6.814 / 6.972 | 8.720 / 9.022 | 1.33x | 221,184 | 7.80e-05 |
| LightGBM | `soa_dedup_blend` | 6.552 / 6.914 | 8.370 / 8.748 | 1.28x | 222,016 | 7.80e-05 |
| LightGBM | `oblivious_simd` | 不可用（max k=23 > 20） | — | — | — | — |
| LightGBM | `oblivious_scalar` | 不可用（max k=23 > 20） | — | — | — | — |
| LightGBM | `oblivious_hybrid` | 13.606 / 18.596 | 14.236 / 19.554 | 2.66x | 277,696 | 9.90e-06 |
| LightGBM | `oblivious_hybrid_blend` | 13.986 / 18.596 | 14.304 / 20.438 | 2.74x | 277,856 | 9.90e-06 |
| LightGBM | `oblivious_simd_blend_regroup` | 不可用（max k=23 > 20） | — | — | — | — |
| LightGBM | `oblivious_hybrid_blend_regroup` | 13.624 / 18.134 | 14.332 / 19.722 | 2.67x | 277,888 | 9.90e-06 |

方法选用建议（依据上表与模型结构）：

| 场景 | 推荐方法 | 取舍与限制 |
|------|----------|------------|
| CatBoost 等对称树，全部树同 k≤20，fill≈1，float32+SIMD | `oblivious_simd_blend_regroup`（k 混合时 `oblivious_hybrid_blend_regroup`） | Zen3 1.122/1.222，AWS 0.986/1.054；`.rodata` 138,656 B 比 `oblivious_simd` 少 8.7%；`oblivious_hybrid_blend` 慢 1.32x，`soa_dedup_blend` 慢 2.12x |
| XGBoost/LightGBM 等非对称树，depth≤12，fill 中等，float32+SIMD | `soa`（需显式传入，`auto` 因 fill<0.5 不纳入候选） | Zen3 XGBoost 5.150/5.950、LightGBM 5.110/6.212；AWS 6.662/6.926、6.764/6.954；LightGBM 上 `oblivious_hybrid*`/`branch_free` 慢 2.66~2.85x |
| XGBoost 在 Ice Lake，只追 p50 且可接受较高 p99 | `oblivious_hybrid_blend`（AWS p50 5.252 略快于 `soa` 6.662） | p99 15.188 高于 `soa` 的 6.926；Zen3 上 `soa` 5.150 明显更快，跨 CPU 稳定选 `soa` |
| p99 尾延迟敏感或需跨 CPU 稳定 | `soa`；CatBoost 则 `oblivious_simd_blend_regroup` | XGBoost p99 Zen3 5.950、AWS 6.926；LightGBM p99 Zen3 6.212、AWS 6.954；CatBoost 最快方法 p99 1.222/1.054 也最低 |
| 只读体积或 I-cache 受限 | `branch_free`（CatBoost 36,508 B；XGBoost 21,396 B；LightGBM 35,332 B） | 延迟非最低：CatBoost p50 为最快的 7.45x，LightGBM 为 `soa` 的 2.85x；无 LUT 且任意深度可用，小模型时可驻 L1i |
| 无 AVX2 或 float64 目标 | CatBoost `oblivious_scalar`；XGBoost/LightGBM 选 `branch_free` 或 `oblivious_hybrid` | CatBoost `oblivious_scalar` Zen3 3.126/3.266、AWS 3.200/3.216；XGBoost/LightGBM max k>20 无 `oblivious_scalar`；LightGBM `oblivious_hybrid` 13.606/18.596 比 `branch_free` 略快，XGBoost 反之 |
| 高对称或高去重森林，且需要 SoA 兼容路径 | `soa_dedup_blend` | CatBoost Zen3 2.384/2.504、AWS 2.144/2.194，仍慢于 blend_regroup；XGBoost/LightGBM 上 `soa_dedup*` 均慢于 `soa` |
| 不想手选方法 | `auto` | 按静态护栏生成候选并在目标机构建期微基准选最快；Zen3 深度 6 实测：CatBoost 选 `oblivious_hybrid_blend_regroup`（与 `oblivious_simd_blend_regroup` 1.122 持平），XGBoost/LightGBM 选 `oblivious_hybrid_blend`；三模型 `soa` 均因预估 285,500 B 超 256 KiB 预算未入候选，XGBoost/LightGBM 另有 `fill<0.5`；需 `soa` 时显式传入 |

`auto` 构建期选型实测（Zen3，`analyze_auto_selection(model)`）：

| 模型 | 静态护栏可行候选 | 构建期微基准选中 | 选中方法在主表 Zen3 p50/p99 (ns/tree) |
|------|------------------|------------------|----------------------------------------|
| CatBoost | `branch_free`, `oblivious_hybrid`, `oblivious_hybrid_blend`, `oblivious_hybrid_blend_regroup`, `oblivious_simd`, `oblivious_simd_blend_regroup`, `soa_dedup`, `soa_dedup_blend`（8 个） | `oblivious_hybrid_blend_regroup` | 1.122 / 1.222 |
| XGBoost | `branch_free`, `oblivious_hybrid`, `oblivious_hybrid_blend`, `oblivious_hybrid_blend_regroup`（4 个） | `oblivious_hybrid_blend` | 8.076 / 19.136 |
| LightGBM | `branch_free`, `oblivious_hybrid`, `oblivious_hybrid_blend`, `oblivious_hybrid_blend_regroup`（4 个） | `oblivious_hybrid_blend` | 13.986 / 18.596 |

关键口径说明：

- **XGBoost `branch_free` 旧值 0.882 ns/tree 已核查更正**：旧基准使用 XGBoost 默认 `min_child_weight=1`，在 469 样本上后期 Hessian 衰减，500 棵树中有 370 棵退化为深度 1 树桩，平均叶数 2.964，实际最大深度仅 5。`branch_free` 实测的是浅树延迟，不能代表深度 6。设 `min_child_weight=0, lambda=0` 后 500 棵树全部深度 6，`branch_free` 为 8.016 ns/tree，SoA 为 5.150 ns/tree。
- **LightGBM 深度修正**：旧配置 `num_leaves=31/63/127` 未设 `max_depth`，实际最大深度 15（437 棵树），因此当时记作“depth 15 无法运行 SoA”。设 `max_depth=6` 后实际最大深度为 6，SoA 可生成并实测 5.110 ns/tree；`oblivious_simd`/`oblivious_simd_blend_regroup` 仍因 max k=23 > 20 不可用，`oblivious_hybrid*` 可用但慢于 SoA。
- 三个深度 6 模型的预估 SoA 只读字节均为 285,500 B，超过 `auto` 默认 256 KiB 预算；XGBoost/LightGBM 的填充率 0.364/0.279 还低于 `fill>=0.5` 护栏，因此 `auto` 不把 `soa` 放入候选。显式 `method="soa"` 可直接使用（`max_depth=6<=12`），并在 XGBoost/LightGBM Zen3 上 p50 最快；上表 `soa` 为显式方法实测，`auto` 仍按目标机微基准在可行候选中选最快方法。
- 已测方法 Zen3 与 AWS 结果均 `n_gt_1e4=0`，最大绝对误差 1.91e-6~7.80e-5（`if_else` 本地误差 2.55e-6~5.34e-5）；完整方法结果、AWS AVX2 编译对照与 16 通道逐方法对照见 [docs/OPTIMIZATION_HISTORY_AND_LIMITS.md](docs/OPTIMIZATION_HISTORY_AND_LIMITS.md) 的“深度 6 同口径重测”小节及本页下方补充表。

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

16 通道在 CatBoost 上慢 1.01x~1.15x（500/500 棵全走 LUT，宽度惩罚随 LUT 覆盖树数增加），XGBoost/LightGBM 在 0.99x~1.01x 内（深度 6 LUT 覆盖仅 2~20/500 棵）；因此 `target_isa="auto"` 固定选 8 通道，16 通道仅显式 opt-in。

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
- 方法：主表 10 个生产方法 + `if_else`，以及 `auto` 构建期选型；覆盖 SIMD/标量、LUT/hybrid、blend/regroup、SoA/dedup。
- 硬件与编译：Zen3（AVX2，g++ 13.3.0）与 Ice Lake 2 vCPU（g++ 15.2.0，AVX2 编译/原生/AVX-512 16 通道）；每个配置报告 p50/p99、`.rodata`、最大绝对误差与 `n_gt_1e4`。
- 正确性：已测组合 `n_gt_1e4=0`，float32 最大绝对误差 1.91e-6~7.80e-5；`accum_double=True` 误差 8.44e-8。

| 局限/阻塞项 | 当前边界 | 解锁判据或说明 |
|-------------|----------|----------------|
| perf 硬件计数器（BLOCKED） | 本机 `perf_event_paranoid=4`；AWS root 设为 `-1` 后 Nitro 仍报 `No supported events`，无 CPU PMU | 使用 bare-metal 或暴露 CPU PMU 的实例/权限；解锁后采集 cycles/instructions/cache-misses 并与工作集推断交叉验证 |
| performance 调频 / 本机关闭 SMT（BLOCKED） | 本机 `scaling_governor` 与 `smt/control` 不可写；AWS SMT 开关差异 <1% | 本机需 root/运维授权；AWS 结果不外推其他机器 |
| 非 x86-64 架构 | 仅测 x86-64 AVX2/AVX-512，未测 ARM/NEON 等 | 新增架构需在目标机重跑同口径基准，不能外推当前延迟 |
| float64 延迟表 | 主表均为 float32；`accum_double=True` 有正确性与历史性能数据（p50 约 +5%~10%） | 需要 float64 延迟结论时在目标机同口径复测 |
| `if_else` 的 AWS 数据 | 仅本地 Zen3 补充实测，AWS 未测 | 如需跨 CPU 对照，在目标机按同 harness 补测 |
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
    method="auto",          # auto/soa/soa_dedup/soa_dedup_blend/branch_free/oblivious_scalar/oblivious_simd/oblivious_hybrid/oblivious_hybrid_blend/oblivious_simd_blend_regroup/oblivious_hybrid_blend_regroup
    float_type="float",     # "float" 或 "double"
    compiler="g++",         # g++ 路径
    std=None,               # C++ 标准 (None=自动检测)
    extra_flags=None,       # 额外编译参数
    accum_double=False,     # 叶值累加用 double（返回仍为 float_type）
    target_isa="auto",      # auto/avx2/avx512/scalar，自动选生成器与编译 flags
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
| `method="auto"` | 生成可行候选并在目标机编译计时后选最快者 | SIMD 目标 + float32 时纳入 oblivious/soa 候选；默认 8 通道，显式 `target_isa="avx512"` 时 16 通道 |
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

`soa`、`oblivious_simd*`、`oblivious_hybrid_blend*`、`soa_dedup*` 需要 SIMD 目标与 float32，`target_isa="scalar"` 或 `float_type="double"` 显式调用会报错。其余生成参数：`float_type="float"|"double"`（double 禁用 SIMD LUT）；`accum_double=True`（叶值存储不变，累加与 C++ `predict` 返回 double，`build_so` 最终单次舍入到 `float_type`，不支持 `cstyle=True`）；`group_size=None|0|正整数`（`branch_free`/`if_else` 每函数树数，`0` 不分组）。显式 `method` 直接生成对应方法，`auto` 才执行构建期微基准。

## 版本兼容性

| 模型库 | 版本 | 状态 |
|--------|------|------|
| LightGBM | 4.x | ✅ |
| XGBoost | 2.x / 3.0.x | ✅ |
| CatBoost | 1.2.x | ✅ |