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

## 可测试范围与结论

1. 本机可测试全部要求 AVX2/SSE4.2/FMA 的代码路径，包括 `oblivious_simd`、`oblivious_hybrid` 的 SIMD 分组、`soa` 以及 AVX2 gather 探针。
2. 本机无法测试要求 AVX-512、AVX-VNNI、AMX 的代码路径；当前仓库未使用这些指令，因此不影响现有测试覆盖。
3. 4 项失败与指令集、CPU 信号无关，根因是断言未跟随近期代码变更以及 XGBoost 3.0.5 的 `base_score` 格式变化。
4. 历史性能数字和 demo 精度说明不能直接作为当前版本在本机的结论；以本次复测命令输出和单元测试断言为准。
