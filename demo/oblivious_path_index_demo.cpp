/**
 * 方案一：Oblivious 树路径索引 SIMD 推理（单样本，8 树并行）
 *
 * 数据结构：
 *   oblivious 树 per-level 表示：
 *     feat[D]    - 每层的 feature ID
 *     thres[D]   - 每层的 threshold
 *     lut[2^D]   - 叶子预测值查找表
 *
 * 推理算法（路径索引）：
 *   path = 0
 *   for d in 0..D-1:
 *       path |= (features[feat[d]] > thres[d]) << d
 *   return lut[path]
 *
 * 三种实现：
 *   A) 标量版（逐树遍历）
 *   B) SIMD gather 版（8 树并行，gather 特征值）
 *   C) SIMD 无 gather 版（8 树共享众数 feature → set1 广播）
 *
 * 编译：g++ -O3 -mavx2 -std=c++17 -o oblivious_path_index_demo oblivious_path_index_demo.cpp
 */

#include "oblivious_model_data.hpp"
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <chrono>

// ========== A) 标量版 ==========
static float predict_scalar(const float* feat) {
    float sum = 0.0f;
    for (int t = 0; t < N_TREES; t++) {
        int idx = 0;
        for (int d = 0; d < DEPTH; d++) {
            if (feat[fi[t * DEPTH + d]] > th[t * DEPTH + d])
                idx |= (1 << d);
        }
        sum += lv[t * N_LEAVES + idx];
    }
    return sum;
}

// ========== B) SIMD gather 版（现有 oblivious_simd 方案） ==========
//
// 每层操作：
//   1. load 8 个 feature IDs（连续内存）
//   2. gather 8 个特征值（_mm256_i32gather_ps，不同 feature → 不同位置）
//   3. load 8 个阈值（连续内存）
//   4. SIMD 比较 → 更新 8 个 path
//
// 特征访问模式：gather（8 个不同的内存位置）
//

__attribute__((optimize("O3")))
static float predict_simd_gather(const float* feat) {
    float total = 0.0f;

    for (int g = 0; g < N_GROUPS; g++) {
        __m256i path = _mm256_set1_epi32(0);
        const int32_t* gf = gfi + g * SIMD_W * DEPTH;
        const float* gt = gth + g * SIMD_W * DEPTH;

        for (int d = 0; d < DEPTH; d++) {
            __m256i fids = _mm256_loadu_si256((const __m256i*)(gf + d * SIMD_W));
            __m256 fvals = _mm256_i32gather_ps(feat, fids, 4);
            __m256 ths = _mm256_loadu_ps(gt + d * SIMD_W);
            __m256 cmp = _mm256_cmp_ps(fvals, ths, _CMP_GT_OS);
            __m256i bit = _mm256_and_si256(
                _mm256_castps_si256(cmp), _mm256_set1_epi32(1 << d));
            path = _mm256_or_si256(path, bit);
        }

        alignas(32) int ii[SIMD_W];
        _mm256_store_si256((__m256i*)ii, path);
        const float* gl = glv + g * SIMD_W * N_LEAVES;
        for (int lane = 0; lane < SIMD_W; lane++)
            total += gl[lane * N_LEAVES + ii[lane]];
    }
    return total;
}

// ========== C) SIMD 无 gather 版（方案一核心） ==========
//
// 每组 8 棵树在同一层使用众数 feature：
//   1. 标量 load 1 次特征值
//   2. _mm256_set1_ps 广播到 8 个 lane（无 gather！）
//   3. load 8 个阈值（连续内存）
//   4. SIMD 比较 → 更新 8 个 path
//
// 特征访问模式：标量 load + 广播（1 个内存位置）
// 代价：非众数 feature 的树使用"错误" feature，LUT 已重新计算
//

__attribute__((optimize("O3")))
static float predict_simd_no_gather(const float* feat) {
    float total = 0.0f;

    for (int g = 0; g < N_GROUPS; g++) {
        __m256i path = _mm256_set1_epi32(0);
        const float* gt = nth + g * SIMD_W * DEPTH;

        for (int d = 0; d < DEPTH; d++) {
            float fval = feat[shared_fi[g * DEPTH + d]];
            __m256 fvals = _mm256_set1_ps(fval);
            __m256 ths = _mm256_loadu_ps(gt + d * SIMD_W);
            __m256 cmp = _mm256_cmp_ps(fvals, ths, _CMP_GT_OS);
            __m256i bit = _mm256_and_si256(
                _mm256_castps_si256(cmp), _mm256_set1_epi32(1 << d));
            path = _mm256_or_si256(path, bit);
        }

        alignas(32) int ii[SIMD_W];
        _mm256_store_si256((__m256i*)ii, path);
        const float* nl = nlv_arr + g * SIMD_W * N_LEAVES;
        for (int lane = 0; lane < SIMD_W; lane++)
            total += nl[lane * N_LEAVES + ii[lane]];
    }
    return total;
}

// ========== 基准测试 ==========
static double now_ns() {
    return (double)std::chrono::high_resolution_clock::now()
        .time_since_epoch()
        .count();
}

static constexpr int WARMUP = 1000;
static constexpr int RUNS = 30;
static constexpr int ITERS = 10000;

struct Bench { const char* name; float result; double ns; };

static Bench run_bench(const char* name, float (*fn)(const float*)) {
    volatile float sink = 0;
    for (int i = 0; i < WARMUP; i++) sink = fn(test_features);
    (void)sink;
    double best = 1e18; float last = 0;
    for (int r = 0; r < RUNS; r++) {
        double t0 = now_ns();
        for (int i = 0; i < ITERS; i++) last = fn(test_features);
        double t1 = now_ns();
        double elapsed = (t1 - t0) / ITERS;
        if (elapsed < best) best = elapsed;
    }
    return {name, last, best};
}

int main() {
    printf("Oblivious Path Index SIMD Demo (LightGBM real model)\n");
    printf("====================================================\n");
    printf("Trees=%d  Depth=%d  Leaves=%d  Features=%d\n\n",
           N_TREES, DEPTH, N_LEAVES, N_FEATURES);

    auto rA = run_bench("A) Scalar", predict_scalar);
    auto rB = run_bench("B) SIMD gather", predict_simd_gather);
    auto rC = run_bench("C) SIMD no-gather", predict_simd_no_gather);

    printf("Results:\n");
    printf("  %-20s  result=%+10.6f  %7.1f ns  %5.2f ns/tree\n",
           rA.name, rA.result, rA.ns, rA.ns / N_TREES);
    printf("  %-20s  result=%+10.6f  %7.1f ns  %5.2f ns/tree  (%.2fx)\n",
           rB.name, rB.result, rB.ns, rB.ns / N_TREES, rA.ns / rB.ns);
    printf("  %-20s  result=%+10.6f  %7.1f ns  %5.2f ns/tree  (%.2fx)\n",
           rC.name, rC.result, rC.ns, rC.ns / N_TREES, rA.ns / rC.ns);

    printf("\nPrecision (vs scalar):\n");
    printf("  B vs A: diff=%.6f\n", rB.result - rA.result);
    printf("  C vs A: diff=%.6f (approximate)\n", rC.result - rA.result);

    printf("\nKey insight:\n");
    printf("  gather 版: 精确（与标量一致），但 gather 指令开销 ~4 cycles/elem\n");
    printf("  无 gather 版: 快 %.1fx，但 feature 重叠度仅 15%% → 精度损失大\n",
           rA.ns / rC.ns);

    return 0;
}
