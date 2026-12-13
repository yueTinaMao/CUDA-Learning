// scan_prefix_sum.cu — 主题 12：Scan（并行前缀和）
// Hillis-Steele（带扩展的递归加倍）：每步把距离 d 的前缀加起来，log2(n) 步完成。
// 这里输出 exclusive scan（不含自身）。单块版，n = blockDim = 1024。
// 对应博客 cuda13。
//
// VS：双击 12-scan.slnx，Release/x64 重新生成，Ctrl+F5。
// 命令行： make topic=12-scan src=scan_prefix_sum

#include "common.cuh"
#include <cmath>

__global__ void scan_exclusive(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float smem[];
    float* s_a = smem;               // ping
    float* s_b = smem + n;           // pong
    int tid = threadIdx.x;

    float* p = s_a;
    float* q = s_b;
    p[tid] = in[tid];

    for (int d = 1; d < n; d <<= 1) {
        __syncthreads();
        q[tid] = p[tid] + (tid >= d ? p[tid - d] : 0.0f);
        __syncthreads();
        float* tmp = p; p = q; q = tmp;   // 交换 ping/pong
    }

    // 此时 p 里是 inclusive scan，转成 exclusive
    out[tid] = (tid == 0) ? 0.0f : p[tid - 1];
}

int main() {
    const int n = 1024;                       // 单块，blockDim = n
    size_t bytes = (size_t)n * sizeof(float);

    float* h_in = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    srand(42);
    for (int i = 0; i < n; ++i) h_in[i] = (float)(rand() % 10);   // 0..9

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, bytes));
    CHECK(cudaMalloc(&d_out, bytes));
    CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    size_t shmem = 2 * n * sizeof(float);     // ping + pong 两块
    auto launch = [&]{ scan_exclusive<<<1, n, shmem>>>(d_in, d_out, n); };
    float ms = bench_ms(20, launch);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    // CPU 参考：exclusive prefix sum
    int bad = 0;
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (fabsf(h_out[i] - acc) > 1e-3f) { bad = 1; break; }
        acc += h_in[i];
    }

    double moved = 2.0 * bytes;               // 读一遍 + 写一遍
    printf("=== Scan (exclusive prefix sum)  (n = %d) ===\n", n);
    report("scan", ms, bandwidth_gbs(ms, moved));
    printf("   %s\n", bad ? "FAIL" : "PASS");

    cudaFree(d_in); cudaFree(d_out);
    free(h_in); free(h_out);
    return 0;
}
