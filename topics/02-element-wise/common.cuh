// common.cuh — 主题 02：element-wise 通用工具
// 统一封装：错误检查、kernel 计时(cudaEvent)、访存带宽(GB/s)计算。
// element-wise 是「访存受限(memory-bound)」算子，带宽比耗时更能说明问题。
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t _e = (call);                                           \
        if (_e != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(_e), __FILE__, __LINE__);           \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

// 用 cudaEvent 给 kernel 计时，返回平均毫秒。先 warm-up 一次，
// 避免把首次 launch / 上下文初始化算进结果。
// launch 用模板接收（不要用 std::function）：lambda 里含 kernel 启动。
template <typename Launch>
static inline float bench_ms(int iters, Launch launch) {
    launch();                       // warm-up
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) launch();
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0.f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

// 实测访存带宽。bytes_per_call = 一次 kernel 读 + 写的总字节数。
static inline double bandwidth_gbs(float ms_per_call, double bytes_per_call) {
    if (ms_per_call <= 0.f) return 0.0;
    double seconds = ms_per_call * 1e-3;
    return bytes_per_call / seconds / 1e9;   // GB/s（十进制）
}

static inline void report(const char* name, float ms, double gbs) {
    printf("%-12s | %8.4f ms | %8.1f GB/s\n", name, ms, gbs);
}
