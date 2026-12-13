// relu_vec4.cu — 主题 02：Element-wise（float4 向量访存优化）
// 一次读/写 16 字节，减少访存指令数、把带宽利用率拉满。是朴素版最直接的升级。
// 前提：n 是 4 的倍数，指针 16 字节对齐（cudaMalloc 返回 256 字节对齐，满足）。
//
// 编译运行：  make topic=02-element-wise src=relu_vec4

#include "common.cuh"
#include <cmath>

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

int main() {
    const int n = 1 << 26;                       // 与 naive 版同规模，便于对比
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
    int grid  = (n4 + block - 1) / block;
    if (grid > 65535) grid = 65535;

    auto launch = [&]{ relu_vec4<<<grid, block>>>((const float4*)d_x, (float4*)d_y, n4); };
    float ms = bench_ms(20, launch);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int i = 0; i < n; ++i)
        if (fabsf(h_y[i] - fmaxf(h_x[i], 0.f)) > 1e-5f) { bad = 1; break; }

    double moved = 2.0 * bytes;
    printf("ReLU vec4  | %s\n", bad ? "FAIL" : "PASS");
    report("relu/vec4", ms, bandwidth_gbs(ms, moved));

    cudaFree(d_x); cudaFree(d_y);
    free(h_x); free(h_y);
    return 0;
}
