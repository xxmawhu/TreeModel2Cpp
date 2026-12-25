# 高级方法详解

treemodel2cpp 通过少量参数控制代码生成。`method` 决定生成哪种推理方法，`target_isa` 决定目标 CPU 指令集与生成器 lane 宽度，`float_type`、`accum_double`、`group_size` 控制数值与代码组织。所有参数均可在 `gen_header`、`build_so`、`select_method`、`analyze_auto_selection` 或命令行 `model2so.py` 中使用。

## 接口参数与生成方法对照

### 1. `method`：生成方法

| `method` | 生成的代码 | 适用条件 | 说明 |
|----------|------------|----------|------|
| `auto`（默认） | 根据模型统计生成可行候选，在目标机器编译并计时后生成最快候选 | 无 | 默认在 AVX2 机器上使用 8 通道候选；`target_isa="avx512"` 时使用 16 通道候选；标量机器使用标量候选 |
| `soa` | Depth-major SoA 布局 + 8 树 SIMD 遍历 | float32 + SIMD 目标（`avx2` 或显式 `avx512`），推荐 `depth<=12`、填充率高的森林 | 代码体积小，适合较大模型；深度大或稀疏森林可能不如 `branch_free` |
| `branch_free` | 三元表达式展开的逐树计算 | 任意模型 | 无 LUT 内存；小模型代码紧凑、延迟低，是 `auto` 的兜底候选 |
| `if_else` | 逐树 `if-else` 条件分支 | 任意模型 | 代码直接、易于核对，但树多时指令缓存压力大 |
| `oblivious_scalar` | 每棵树生成 LUT，标量索引查表 | 对称树（如 CatBoost）或低 k 树 | 不依赖 SIMD；`k` 过大时 LUT 超出缓存/内存预算 |
| `oblivious_simd` | 同 k 或 padded 预算内的 oblivious LUT + 多树 SIMD 并行查表/累加 | float32 + SIMD 目标（`avx2` 或显式 `avx512`） | AVX2 8 通道；显式 `avx512` 时 16 通道；混合 k 会被补齐到 `2^max_k` |
| `oblivious_hybrid` | 按 k 分组生成 LUT 子命名空间（SIMD 或标量），剩余树用 `branch_free` 遍历 | 任意模型；尤其 k 混合森林 | 按 k 分组不补齐，避免混合 k 时 LUT 膨胀 |
| `oblivious_hybrid_blend` | `oblivious_hybrid` 的 LUT 组改用预广播特征向量 + 编译期静态掩码 blend 供给特征 | float32 + SIMD 目标 | blend 替代 `vgather`/标量装载；AVX2 8 通道，显式 `avx512` 时 16 通道 |
| `oblivious_simd_blend_regroup` | `oblivious_simd` + 预广播 blend + 生成前按特征亲和度重排树组 | float32 + SIMD 目标 | 减少同层 `vblend` 次数；重排只改变 float32 累加顺序，误差仍在容差内 |
| `oblivious_hybrid_blend_regroup` | `oblivious_hybrid` + 每个 k 组内的预广播 blend + 特征亲和度重排 | float32 + SIMD 目标 | 适合 k 混合森林；按 k 组内 8/16 树一组重排 |
| `soa_dedup` | SoA + 层内重复 `(feature, threshold)` 条件去重，单条件层直接广播 | float32 + AVX2，`depth<=12`，去重判据与预算满足 | 高对称/高去重森林（CatBoost、部分 XGBoost）可减少 `.rodata` 与延迟 |
| `soa_dedup_blend` | `soa_dedup` 的可广播层改用预广播静态 blend 特征供给 | 同 `soa_dedup`，且去重判据满足 | 适合高去重且大量可广播层的模型 |
| `cross_sample_simd` | 跨样本批量 SIMD，生成 `predict_batch_cols` 列主序批量接口；AVX2 8 样本通道，显式 `target_isa="avx512"` 为 AVX-512F 16 样本通道 | float32 + SIMD 目标；显式 opt-in，不进入 `auto` | 多请求批量场景：depth≥10 且批量 ≥16 时 16 通道实测快 1.42~1.54x（depth 8/12 拐点待 AVX-512 机器补测，当前建议为暂定）；depth 6 批量场景慢 7%~11%，用 8 通道；单样本 `predict` 兼容标量路径 |

### 2. `target_isa`：目标 CPU 指令集与 lane 宽度

| `target_isa` | 解析行为 | 生成器 | 编译 flags |
|--------------|----------|--------|------------|
| `auto`（默认） | 读取 `/proc/cpuinfo`：有 AVX2 → `avx2`，否则 `scalar`；`auto` 不自动选择 16 通道 | AVX2 8 通道生成器 | `-march=native -mavx2` 等 |
| `avx2` | 显式使用 8 通道 | `__m256` AVX2 intrinsics | `-march=native -mavx2` 等 |
| `avx512` | 显式使用 16 通道（仅 float32） | `__m512` AVX-512F intrinsics + AVX-512VL 编译 flags | `-march=native -mavx512f -mavx512vl` |
| `scalar` | 不启用 SIMD LUT；显式指定仅 SIMD 方法会抛 `ValueError` | 标量 LUT/遍历 | 无 SIMD 强制 flags |

`auto` 在 Ice Lake 等 AVX-512 CPU 上仍选择 8 通道（`-march=native` 会把 256-bit blend 降为 EVEX `vblendmps`），原因见 `OPTIMIZATION_HISTORY_AND_LIMITS.md` 的 AWS Ice Lake 16 通道实测：16 通道在全部测试模型上慢于 8 通道。需要 16 通道时必须显式 `target_isa="avx512"`。`avx512` 仅支持 `float_type="float"`；`double` 会走标量/遍历路径。

### 3. `float_type`、`accum_double`、`group_size` 与 `merge_identical`

| 参数 | 取值 | 对应生成行为 |
|------|------|--------------|
| `float_type` | `"float"`（默认） | LUT、特征向量与累加使用 float32；启用 SIMD LUT 与 blend 路径 |
| `float_type` | `"double"` | 使用 double 实现；SIMD LUT 方法不可用，`auto` 回退标量/遍历 |
| `accum_double` | `False`（默认） | 按 `float_type` 累加；`gen_header` 的 C++ `predict` 返回 `float_type` |
| `accum_double` | `True` | 叶值仍按 `float_type` 存储，但累加使用 double，降低长森林 float32 求和漂移；`gen_header` 的 C++ `predict` 返回 `double`；`build_so` 的 C ABI 仍在返回前单次舍入到 `float_type`；不支持 `cstyle=True` |
| `group_size` | `None`（默认） | `branch_free`/`if_else` 自动决定每函数树数 |
| `group_size` | `0` | 不分组（每棵树独立函数） |
| `group_size` | 正整数 | 每函数组合指定数量树（常用 5~50） |
| `merge_identical` | `True`（默认） | oblivious 生成器（scalar/SIMD/hybrid/blend/regroup）合并各层特征索引与格式化阈值完全相同的树，叶值表逐项相加（double 累加后按 `float_type` 格式化）；只改变 float32 求和顺序。CatBoost 500 树 depth=6 实测 500→281 树（省 43.8%），p50 1.002→0.722、p99 1.122→0.882、569 样本 max 2.179e-6、`n_gt_1e4=0`，指令 2,447→1,964、只读字节 138,688→80,740 |
| `merge_identical` | `False` | 保留原始树数与生成顺序，适用于需要逐位一致或核对逐树生成代码的场景；`soa`/`soa_dedup` 等非 oblivious 路径不受该参数影响 |

### 4. 参数组合约束

- `method` 显式指定时不做 `auto` 构建期微基准，按指定方法生成；`auto` 才运行候选编译/计时。
- `soa`、`oblivious_simd*`、`oblivious_hybrid_blend*`、`soa_dedup*`、`cross_sample_simd` 需要 SIMD 目标与 float32：`target_isa="scalar"` 或 `float_type="double"` 显式调用会报错。
- `cross_sample_simd` 不支持 `accum_double=True` 与 `cstyle=True`；`build_so` 生成 `.so` 时同时导出 `predict` 与 `predict_batch_cols`，批量特征为列主序 `cols[f*stride + start + s]`，尾样本走标量循环。
- `oblivious_simd*` 要求全部树同 k，或 padded LUT 字节在预算内；混合 k 请使用 `oblivious_hybrid*`。
- `oblivious_hybrid*` 与 `soa_dedup*` 的 LUT/内存预算、深度、去重护栏由 `auto` 静态判定；显式方法需自行确认模型满足条件。
- `blend_regroup` 方法只改变 float32 求和顺序，不保证逐位一致；需要逐位一致时使用非 regroup 方法或 `merge_identical=False`。
- float32 + SIMD 且 `accum_double=False` 时，SIMD LUT 生成路径（`oblivious_simd*`、`oblivious_hybrid*` 的 SIMD/blend/regroup 变体）与 `soa` 路径用向量寄存器做叶值累加：每树组一次 `i32gather` 取 8/16 lane 叶值、`addps` 累加到向量累加器、末尾一次水平求和；`accum_double=True` 或 `float_type="double"` 仍走标量累加。深度 6 CatBoost 实测 p50：`oblivious_simd_blend_regroup` 由 1.122 降至 1.002 ns/tree、最大绝对误差 1.353e-6；`soa` 三模型 p50 降 4.4%~8.3%（如 XGBoost 5.148→4.848），569 样本最大绝对误差 XGBoost 7.63e-5；全部 `n_gt_1e4=0`。
- 命令行等价参数：`python3 model2so.py --modelpath MODEL --savepath OUT.so --method METHOD --target_isa ISA --float_type TYPE`。

## auto 选择流程

```
auto 选择流程（target_isa="auto" 解析为 avx2/scalar；avx512 需显式指定）:
  1. oblivious LUT 判据（k ≤ 20，按 k 分组 LUT 字节 ≤ 预算）:
     - 同 k 且 padded n_trees×2^max_k×4 ≤ 预算: SIMD 目标且 float32 → oblivious_simd 与 oblivious_simd_blend_regroup；否则 oblivious_scalar
     - k 混合：oblivious_hybrid（按 k 分组不补齐）；SIMD 目标时增加 oblivious_hybrid_blend 与 oblivious_hybrid_blend_regroup
     - SIMD 生成器 lane 宽度随目标 ISA：auto/avx2=8 通道、显式 avx512=16 通道
  2. SoA 护栏: SIMD 目标且 float32、max_depth ≤ 12 且 填充率 ≥ 0.5 且 预估只读字节 ≤ 预算 → soa
  3. 去重护栏: d1_share ≥ 0.5 或 (填充率 ≥ 0.5 且对称度 ≥ 0.8)，max_depth ≤ 12、float32、SIMD 目标、预估 dedup 字节 ≤ 预算
     → soa_dedup；SIMD 目标再加 soa_dedup_blend
  4. branch_free 恒可用
  5. 默认 measure=True：在目标机器编译并计时所有可行候选，选最快者
```

完整优化过程、失败方案、局限性、其他机器复现与结果合并流程见
[docs/OPTIMIZATION_HISTORY_AND_LIMITS.md](OPTIMIZATION_HISTORY_AND_LIMITS.md)。
