// reduce_blockwise.cu — 主题 05：归约（求和）
// 对比两种并行求和：
//   A) naive：每个元素 atomicAdd 到全局累加器（海量原子争用，慢）
//   B) blockwise：块内 shared-memory 树形归约 → 每块只做一次 atomicAdd
// 对应博客 cuda08。这是最经典的 reduce 优化故事。
//
// VS：双击 05-reduction.slnx，Release/x64 重新生成，Ctrl+F5。
// 命令行： make topic=05-reduction src=reduce_blockwise

#include "common.cuh"
#include <cmath>

// A) 朴素：逐元素原子加（演示为什么慢）
__global__ void reduce_atomic_naive(const float* __restrict__ in, float* __restrict__ out, int n) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(out, in[i]);
}

// B) 块内树形归约 + 每块一次 atomicAdd
__global__ void reduce_blockwise(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float local = 0.f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride)
        local += in[i];
    sdata[tid] = local;
    __syncthreads();
    // 树形归约，前半段活跃，无分支发散
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, sdata[0]);
}

int main() {
    const int n = 1 << 24;                 // 16,777,216 = 2^24，float 累加 1.0 精确
    size_t bytes = (size_t)n * sizeof(float);

    float* h_in = (float*)malloc(bytes);
    for (int i = 0; i < n; ++i) h_in[i] = 1.0f;   // 期望和 = n
    double ref = (double)n;

    float* d_in; float* d_out;
    CHECK(cudaMalloc(&d_in, bytes));
    CHECK(cudaMalloc(&d_out, sizeof(float)));
    CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    int block = 256;
    int grid  = 1024;                       // 固定 grid，靠 grid-stride 覆盖全部
    double moved = (double)bytes;           // 只读一遍

    // A) naive
    CHECK(cudaMemset(d_out, 0, sizeof(float)));
    auto la = [&]{ reduce_atomic_naive<<<grid, block>>>(d_in, d_out, n); };
    float msA = bench_ms(20, la);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    float outA; CHECK(cudaMemcpy(&outA, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    bool okA = fabs((double)outA - ref) < 1.0;

    // B) blockwise
    CHECK(cudaMemset(d_out, 0, sizeof(float)));
    auto lb = [&]{ reduce_blockwise<<<grid, block, block * sizeof(float)>>>(d_in, d_out, n); };
    float msB = bench_ms(20, lb);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    float outB; CHECK(cudaMemcpy(&outB, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    bool okB = fabs((double)outB - ref) < 1.0;

    printf("=== Reduction sum  (n = %d, expect %.0f) ===\n", n, ref);
    report("reduce/naive", msA, bandwidth_gbs(msA, moved));
    printf("   %s\n", okA ? "PASS" : "FAIL");
    report("reduce/blockwise", msB, bandwidth_gbs(msB, moved));
    printf("   %s   (vs naive %.1fx)\n", okB ? "PASS" : "FAIL", msA / msB);

    cudaFree(d_in); cudaFree(d_out);
    free(h_in);
    return 0;
}
