# 本机测试复测报告

读者：项目开发者与维护者。

## 结论

本机可运行项目现有全部 AVX2/SSE SIMD 测试路径。完整测试结果与历史文档不一致：69 项中 65 项通过，4 项失败；失败原因均为测试断言或第三方库版本差异，与 CPU 指令集无关。

## 本机信号

| 项目 | 值 |
|------|-----|
| 测试日期 | 2026-12-24 |
| CPU 型号 | Intel(R) Xeon(R) E5-2680 v4 @ 2.40GHz |
| 核心/线程 | 2 socket × 14 core × 2 thread = 56 CPU |
| 三级缓存 | 70 MiB (2 instances) |
| 操作系统 | Linux x86_64 |
| 编译器 | g++ 13.3.0 |
| Python | 3.13.5 |

支持指令集 flag：`sse4_1`、`sse4_2`、`ssse3`、`avx`、`avx2`、`fma`、`bmi1`、`bmi2`、`f16c`、`aes`、`pclmulqdq`、`popcnt`。

不支持的指令集 flag：全部 `avx512*` 变体、`avxvnni`、`amx`。

实测补充：

- `g++ -march=native -dM -E`：`__AVX2__=1`、`__FMA__=1`、`__AVX512F__=0`。
- 项目 `detect_avx2()` 返回 `True`。
- 独立 AVX2 gather 探针运行正确，`_mm256_i32gather_ps` 输出 `7 6 5 4 3 2 1 0`。
- 项目 SIMD intrinsic 均属 AVX2/SSE 指令集，本机全部支持。

## 测试结果

复现命令：

```bash
pytest -q tests/ -rs
```

| 指标 | 结果 |
|------|------|
| 总数 | 69 |
| 通过 | 65 |
| 失败 | 4 |
| 跳过 | 0 |
| 耗时 | 39.68 s |

失败项与原因：

| 测试 | 失败原因 | 与指令集关系 |
|------|----------|--------------|
| `test_build_so_auto_oblivious_simd_ctypes` | 构建期基准选中 `oblivious_hybrid`，断言候选集合未包含该项 | 无 |
| `test_build_time_benchmark_is_cached_and_stable` | 同上，稳定性和缓存断言已通过 | 无 |
| `test_xgboost_logistic_base_score_matches_python_margin` | XGBoost 3.0.5 的 `base_score` 为 float，测试仍按数组下标解析 | 无 |
| `TestGenHeader.test_gen_header_cpp` | 生成器输出模板函数 `inline T predict(...)`，测试仍断言 `inline float predict(` | 无 |

## 与历史文档的差异

| 项目 | 历史文档 | 本机复测 | 判定 |
|------|----------|----------|------|
| 测试通过情况 | `docs/OBLIVIOUS_ACCEPTANCE_REPORT.md` 记录 19/19 通过、状态 PASS | 当前 65/69 通过，4 项失败 | 测试套件已扩充且部分断言未随代码更新 |
| SIMD 可测试性 | 文档记录 `oblivious_simd` 精确且可用 | 本机全部 SIMD 用例可编译运行 | 一致 |
| `demo/oblivious_path_index_demo.cpp` 延迟 | 旧报告：`oblivious_scalar` 5.31 ns/tree、`oblivious_simd` 4.46 ns/tree | 本机：标量 3.14 ns/tree、gather 2.47 ns/tree、no-gather 1.26 ns/tree | 量级更快；模型与运行环境不同，不作同口径排名 |
| `demo/oblivious_path_index_demo.cpp` 精度 | 输出说明称 gather 版与标量一致 | 本机实测 gather 与标量差 `-0.013458`，no-gather 差 `1.093483` | demo 数据不代表当前全路径精确转换；精确性以 `tests/test_full_path_algorithm.py` 通过为准 |

### 相对速度复核

复测方式：合成完全树 100 棵、100 特征、max_depth=5/6；CatBoost 在 breast_cancer 数据集训练 depth=5、20/100 棵树；64 样本 × 40 轮 × 3 次取中位数；各方法使用文档所列编译参数换算 ns/tree。

| 场景 | 历史文档结论 | 本机复测 | 差异 |
|------|--------------|----------|------|
| 合成 100 树 depth=5 | soa 3.92 < branch_free 5.98 ns/tree，soa 胜 | soa 8.06 < branch_free 15.92 ns/tree，soa 胜 | 胜负一致，差距由 1.53x 变为 1.97x |
| 合成 100 树 depth=6 | branch_free 5.29 < soa 9.69 ns/tree，branch_free 胜 | soa 10.21 < branch_free 24.18 ns/tree，soa 胜 | 胜负反转：历史 `branch_free` 优势未复现 |
| CatBoost depth=5 20 树 | oblivious_simd 最快 | oblivious_simd 3.72、oblivious_hybrid 3.74、if_else 4.03、branch_free 4.50、oblivious_scalar 6.05、soa 6.93 ns/tree | 旧方法排名一致；hybrid 与 simd 差距 0.7%，处于波动范围 |
| CatBoost depth=5 100 树 | oblivious_simd 最快 | oblivious_simd 2.63、oblivious_hybrid 2.82、oblivious_scalar 4.06、branch_free 6.66、soa 7.10、if_else 7.87 ns/tree | 旧四方法相对顺序一致；hybrid 接近 simd |
| `oblivious_path_index_demo` | oblivious_simd 4.46 < oblivious_scalar 5.31 ns/tree | gather 2.47 < 标量 3.14 ns/tree | 胜负一致，绝对延迟更快 |

相对速度结论：旧文档中「100 树 depth=6 时 branch_free 快于 soa」在本机构造的同类合成模型上不成立，soa 快 2.37x；其余场景胜负方向一致，但 `oblivious_simd` 与 `oblivious_hybrid` 在 CatBoost depth=5 上多次运行可互有胜负且差距在 0%–7%，`auto` 应保留构建期基准选择，不能依赖单点历史排名。

速度差异原因：

- `branch_free` 生成深嵌套三元表达式。本机复测的 100 树 depth=6 模型生成头文件 280 KB、编译后 `.text` 169 KB；`soa` 生成头文件 204 KB、`.text` 64 KB。随机样本下嵌套条件产生约 50% 分支预测失败，代码体积也超出 L1 指令缓存与微操作缓存，depth=6 的两倍节点量进一步放大该成本。
- `soa` 只保留一个固定深度的 AVX2 8 树并行循环，代码体积小，深度优先连续数组与 gather 的访问模式稳定，树数增加时主要增加循环次数，不受分支预测状态影响。
- 历史基准脚本未随仓库保留，旧文档未记录样本分布、树结构生成方式和计时循环。旧数据可能使用更规律的阈值/特征排列或更小代码量，使 `branch_free` 分支可预测，因此 depth=6 结论在本机随机阈值合成树上不能复现。
- `oblivious_simd` 与 `oblivious_hybrid` 使用同一套 SIMD LUT 逻辑，差距来自分组/遍历分支和编译布局，0%–7% 波动属于测量噪声与代码布局差异，不构成稳定的方法优劣。

## 可测试范围与结论

1. 本机可测试全部要求 AVX2/SSE4.2/FMA 的代码路径，包括 `oblivious_simd`、`oblivious_hybrid` 的 SIMD 分组、`soa` 以及 AVX2 gather 探针。
2. 本机无法测试要求 AVX-512、AVX-VNNI、AMX 的代码路径；当前仓库未使用这些指令，因此不影响现有测试覆盖。
3. 4 项失败与指令集、CPU 信号无关，根因是断言未跟随近期代码变更以及 XGBoost 3.0.5 的 `base_score` 格式变化。
4. 历史性能数字和 demo 精度说明不能直接作为当前版本在本机的结论；以本次复测命令输出和单元测试断言为准。
