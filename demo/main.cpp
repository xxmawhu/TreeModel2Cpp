#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "model_if_else.hpp"
#include "model_branch_free.hpp"
#include "model_bool_opr.hpp"

constexpr int N_RUNS = 30;
constexpr int N_FEATURES = 50;
constexpr int N_ITER = 10000;

static float samples[N_ITER * N_FEATURES];
static std::vector<float> fv_cache[N_ITER];

void init_samples() {
    srand(42);
    for (int i = 0; i < N_ITER * N_FEATURES; i++) {
        samples[i] = (float)rand() / RAND_MAX;
    }
    for (int i = 0; i < N_ITER; i++) {
        fv_cache[i] = std::vector<float>(&samples[i * N_FEATURES], &samples[(i + 1) * N_FEATURES]);
    }
}

void verify_correctness() {
    printf("=== Correctness ===\n");
    float max_err = 0;
    for (int i = 0; i < N_ITER; i++) {
        float r1 = ml_if_else::predict(fv_cache[i]);
        float r2 = ml_branch_free::predict(fv_cache[i]);
        float r3 = ml_bool_opr::predict(fv_cache[i]);
        float err = std::abs(r1 - r2);
        if (err > max_err) max_err = err;
        err = std::abs(r1 - r3);
        if (err > max_err) max_err = err;
    }
    printf("Max error: %.9e %s\n", max_err, max_err < 1e-6f ? "(PASSED)" : "(FAILED)");
}

double measure_timer_overhead() {
    double times[N_RUNS];
    volatile float sink = 0;
    (void)sink;
    
    for (int run = 0; run < N_RUNS; run++) {
        auto start = std::chrono::high_resolution_clock::now();
        auto end = std::chrono::high_resolution_clock::now();
        times[run] = std::chrono::duration<double, std::nano>(end - start).count();
    }
    
    double sum = 0;
    for (int i = 0; i < N_RUNS; i++) sum += times[i];
    return sum / N_RUNS;
}

template<typename Func>
void benchmark(const char* name, Func func, double timer_overhead_ns) {
    printf("--- %s ---\n", name);
    
    double times[N_RUNS];
    
    for (int run = 0; run < N_RUNS; run++) {
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < N_ITER; i++) {
            volatile float r = func(fv_cache[i]);
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        times[run] = (std::chrono::duration<double, std::nano>(end - start).count() - timer_overhead_ns) / N_ITER;
    }
    
    double sum = 0, sum2 = 0;
    for (int i = 0; i < N_RUNS; i++) {
        sum += times[i];
        sum2 += times[i] * times[i];
    }
    
    double mean = sum / N_RUNS;
    double variance = sum2 / N_RUNS - mean * mean;
    double std_dev = std::sqrt(variance);
    double se = std_dev / std::sqrt((double)N_RUNS);
    
    printf("Latency: %.2f +/- %.2f ns\n", mean, se);
    printf("Per tree: %.4f +/- %.4f ns\n\n", mean / 100, se / 100);
}

int main() {
    printf("============================================================\n");
    printf("treemodel2cpp Benchmark (vector overhead excluded)\n");
    printf("============================================================\n");
    printf("Config: depth=5, leaves=40, trees=100\n");
    printf("Method: %d runs, %d iter/run\n\n", N_RUNS, N_ITER);
    
    init_samples();
    
    double timer_overhead = measure_timer_overhead();
    printf("Timer overhead: %.2f ns\n\n", timer_overhead);
    
    verify_correctness();
    printf("\n=== Performance ===\n\n");
    
    auto if_else_fn = [](const std::vector<float>& v) -> float { return ml_if_else::predict(v); };
    auto branch_free_fn = [](const std::vector<float>& v) -> float { return ml_branch_free::predict(v); };
    auto bool_opr_fn = [](const std::vector<float>& v) -> float { return ml_bool_opr::predict(v); };
    
    benchmark("IF-ELSE", if_else_fn, timer_overhead);
    benchmark("Branch-Free", branch_free_fn, timer_overhead);
    benchmark("Bool-Opr", bool_opr_fn, timer_overhead);
    
    return 0;
}
