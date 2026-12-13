// layernorm.cu — 主题 11：Normalization（LayerNorm）
// 每行独立：mean = Σx / C；var = Σ(x-mean)^2 / C；out = (x-mean)/sqrt(var+eps) * w + b。
// 一个 block 处理一行，块内归约求 sum 与 sumsq。对应博客 cuda11 / cuda12。
//
// VS：双击 11-normalization.slnx，Release/x64 重新生成，Ctrl+F5。
// 命令行： make topic=11-normalization src=layernorm

#include "common.cuh"
#include <cmath>

#define COLS 256          // 归一化维度 = blockDim

__global__ void layernorm(const float* __restrict__ in, float* __restrict__ out,
                          const float* __restrict__ w, const float* __restrict__ b,
                          int cols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* rin = in + (size_t)row * cols;
    float* rout = out + (size_t)row * cols;

    __shared__ float s[COLS];
    float x = rin[tid];

    // 1) 求和 -> mean
    s[tid] = x; __syncthreads();
    for (int st = COLS / 2; st > 0; st >>= 1) {
        if (tid < st) s[tid] += s[tid + st];
        __syncthreads();
    }
    float mean = s[0] / cols;

    // 2) 求平方和 -> var
    float d = x - mean;
    s[tid] = d * d; __syncthreads();
    for (int st = COLS / 2; st > 0; st >>= 1) {
        if (tid < st) s[tid] += s[tid + st];
        __syncthreads();
    }
    float var = s[0] / cols;
    float invstd = rsqrtf(var + eps);

    // 3) 归一化 + 仿射
    rout[tid] = d * invstd * w[tid] + b[tid];
}

int main() {
    const int rows = 1 << 16;            // 65536 行
    const int cols = COLS;               // 256
    const int n = rows * cols;
    size_t bytes = (size_t)n * sizeof(float);

    float* h_in = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    float h_w[COLS], h_b[COLS];
    srand(7);
    for (int i = 0; i < n; ++i) h_in[i] = (float)(rand() / (double)RAND_MAX * 2.0 - 1.0);
    for (int c = 0; c < cols; ++c) { h_w[c] = 1.0f + 0.1f * c; h_b[c] = 0.01f * c; }

    float *d_in, *d_out, *d_w, *d_b;
    CHECK(cudaMalloc(&d_in, bytes));
    CHECK(cudaMalloc(&d_out, bytes));
    CHECK(cudaMalloc(&d_w, cols * sizeof(float)));
    CHECK(cudaMalloc(&d_b, cols * sizeof(float)));
    CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_w, h_w, cols * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, cols * sizeof(float), cudaMemcpyHostToDevice));

    float eps = 1e-5f;
    auto launch = [&]{ layernorm<<<rows, cols>>>(d_in, d_out, d_w, d_b, cols, eps); };
    float ms = bench_ms(20, launch);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    // CPU 参考：校验前 16 行
    int bad = 0;
    for (int r = 0; r < 16 && !bad; ++r) {
        const float* rin = h_in + (size_t)r * cols;
        double mean = 0; for (int c = 0; c < cols; ++c) mean += rin[c]; mean /= cols;
        double var = 0;  for (int c = 0; c < cols; ++c) { double dd = rin[c] - mean; var += dd * dd; } var /= cols;
        double invstd = 1.0 / sqrt(var + eps);
        for (int c = 0; c < cols; ++c) {
            float ref = (float)((rin[c] - mean) * invstd * h_w[c] + h_b[c]);
            if (fabsf(h_out[(size_t)r * cols + c] - ref) > 1e-2f) { bad = 1; break; }
        }
    }

    double moved = 2.0 * bytes;          // 读一遍 + 写一遍
    printf("=== LayerNorm  (rows = %d, cols = %d) ===\n", rows, cols);
    report("layernorm", ms, bandwidth_gbs(ms, moved));
    printf("   %s\n", bad ? "FAIL" : "PASS");

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_w); cudaFree(d_b);
    free(h_in); free(h_out);
    return 0;
}
