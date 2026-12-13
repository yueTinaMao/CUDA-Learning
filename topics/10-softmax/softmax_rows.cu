// softmax_rows.cu — 主题 10：Softmax（按行）
// 每行独立做 softmax：out[i] = exp(x[i]-max) / sum(exp(x-max))。
// 一个 block 处理一行；块内归约求 max 与 sum，数值稳定（减 max）。
// 对应博客 cuda10。
//
// VS：双击 10-softmax.slnx，Release/x64 重新生成，Ctrl+F5。
// 命令行： make topic=10-softmax src=softmax_rows

#include "common.cuh"
#include <cmath>

#define COLS 256          // 每行长度 = blockDim

__global__ void softmax_rows(const float* __restrict__ in, float* __restrict__ out, int cols) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* rin = in + (size_t)row * cols;
    float* rout = out + (size_t)row * cols;

    __shared__ float s[COLS];
    float x = rin[tid];

    // 1) 求行 max（树形归约）
    s[tid] = x; __syncthreads();
    for (int st = COLS / 2; st > 0; st >>= 1) {
        if (tid < st) s[tid] = fmaxf(s[tid], s[tid + st]);
        __syncthreads();
    }
    float mx = s[0];

    // 2) 求 sum(exp(x - max))
    float e = __expf(x - mx);
    s[tid] = e; __syncthreads();
    for (int st = COLS / 2; st > 0; st >>= 1) {
        if (tid < st) s[tid] += s[tid + st];
        __syncthreads();
    }
    float sum = s[0];

    // 3) 归一化
    rout[tid] = e / sum;
}

int main() {
    const int rows = 1 << 16;            // 65536 行
    const int cols = COLS;               // 256
    const int n = rows * cols;
    size_t bytes = (size_t)n * sizeof(float);

    float* h_in = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    srand(1234);
    for (int i = 0; i < n; ++i) h_in[i] = (float)(rand() / (double)RAND_MAX * 6.0 - 3.0);

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, bytes));
    CHECK(cudaMalloc(&d_out, bytes));
    CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    auto launch = [&]{ softmax_rows<<<rows, cols>>>(d_in, d_out, cols); };
    float ms = bench_ms(20, launch);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    // CPU 参考：校验前 16 行
    int bad = 0;
    for (int r = 0; r < 16 && !bad; ++r) {
        const float* rin = h_in + (size_t)r * cols;
        float mx = rin[0]; for (int c = 1; c < cols; ++c) mx = fmaxf(mx, rin[c]);
        double sum = 0; for (int c = 0; c < cols; ++c) sum += exp((double)rin[c] - mx);
        for (int c = 0; c < cols; ++c) {
            float ref = (float)(exp((double)rin[c] - mx) / sum);
            if (fabsf(h_out[(size_t)r * cols + c] - ref) > 1e-3f) { bad = 1; break; }
        }
    }

    double moved = 2.0 * bytes;          // 读一遍 + 写一遍
    printf("=== Softmax rows  (rows = %d, cols = %d) ===\n", rows, cols);
    report("softmax", ms, bandwidth_gbs(ms, moved));
    printf("   %s\n", bad ? "FAIL" : "PASS");

    cudaFree(d_in); cudaFree(d_out);
    free(h_in); free(h_out);
    return 0;
}
