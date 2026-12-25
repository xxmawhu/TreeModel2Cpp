# treemodel2cpp

将 LightGBM/XGBoost/CatBoost 树模型编译为 **零依赖 .so 共享库**，提供 C API `float predict(float* fv)`。

发行名与导入包均为 `treemodel2cpp`。

## 功能特性

- 一行代码将模型编译为 .so，可被任何语言通过 ctypes/dlopen/FFI 调用
- 零 libstdc++ 依赖 (`-static-libstdc++ -static-libgcc`)
- 自动检测 g++ 支持的最高 C++ 标准
- 精度: Python 与 C++ 最大误差 < 1e-7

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

`auto` 在 AVX-512 机器上仍选 8 通道生成器：AWS Ice Lake 实测 16 通道在全部测试模型上慢于 8 通道（如 CatBoost `blend_regroup` 1.142 vs 0.988 ns/tree），而 `-march=native` 仍可把 AVX2 源码的 blend 编译为 EVEX 指令。需要 16 通道时显式传 `target_isa="avx512"`。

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