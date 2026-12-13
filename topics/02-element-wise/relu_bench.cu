// relu_bench.cu — 主题 02：Element-wise 基准（单 main，naive vs vec4 对比）
// 一个程序里跑两种实现，直接打印带宽对比。对应博客 cuda05。
//
// VS：双击 02-element-wise.slnx 打开，设为启动项目，Ctrl+F5 运行。
// 命令行： make topic=02-element-wise src=relu_bench

#include "common.cuh"
#include <cmath>

// 朴素版：标量访存
__global__ void relu(const float* __restrict__ x, float* __restrict__ y, int n) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = fmaxf(x[i], 0.f);
}

// 向量版：float4 一次搬 16 字节
__global__ void relu_vec4(const float4* __restrict__ x, float4* __restrict__ y, int n4) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = x[i];
        v.x = fmaxf(v.x, 0.f);
        v.y = fmaxf(v.y, 0.f);
        v.z = fmaxf(v.z, 0.f);
        v.w = fmaxf(v.w, 0.f);
        y[i] = v;
    }
}

static bool verify(const float* h_x, const float* h_y, int n) {
    for (int i = 0; i < n; ++i)
        if (fabsf(h_y[i] - fmaxf(h_x[i], 0.f)) > 1e-5f) return false;
    return true;
}

int main() {
    const int n = 1 << 26;                 // 67,108,864 元素（是 4 的倍数）
    const int n4 = n / 4;
    size_t bytes = (size_t)n * sizeof(float);

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    for (int i = 0; i < n; ++i) h_x[i] = (float)((i % 7) - 3);

    float *d_x, *d_y;
    CHECK(cudaMalloc(&d_x, bytes));
    CHECK(cudaMalloc(&d_y, bytes));
    CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));

    int block = 256;
    double moved = 2.0 * bytes;            // 读 n + 写 n

    // ---- naive ----
    int grid1 = (n + block - 1) / block; if (grid1 > 65535) grid1 = 65535;
    CHECK(cudaMemset(d_y, 0, bytes));
    auto l1 = [&]{ relu<<<grid1, block>>>(d_x, d_y, n); };
    float ms1 = bench_ms(20, l1);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok1 = verify(h_x, h_y, n);

    // ---- vec4 ----
    int grid2 = (n4 + block - 1) / block; if (grid2 > 65535) grid2 = 65535;
    CHECK(cudaMemset(d_y, 0, bytes));
    auto l2 = [&]{ relu_vec4<<<grid2, block>>>((const float4*)d_x, (float4*)d_y, n4); };
    float ms2 = bench_ms(20, l2);
    CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok2 = verify(h_x, h_y, n);

    printf("=== Element-wise ReLU  (n = %d, %zu MB) ===\n", n, bytes >> 20);
    report("relu/naive", ms1, bandwidth_gbs(ms1, moved));
    printf("   %s\n", ok1 ? "PASS" : "FAIL");
    report("relu/vec4 ", ms2, bandwidth_gbs(ms2, moved));
    printf("   %s   (vs naive %.2fx)\n", ok2 ? "PASS" : "FAIL", ms1 / ms2);

    cudaFree(d_x); cudaFree(d_y);
    free(h_x); free(h_y);
    return 0;
}
