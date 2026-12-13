// relu.cu — 主题 02：Element-wise（朴素实现）
// ReLU: y = max(x, 0)。最典型的逐元素算子：输出与输入同形状、彼此独立。
// 对应博客 cuda05（原理与实现）。瓶颈几乎全在显存带宽，不在算力。
//
// 编译运行：  make topic=02-element-wise src=relu

#include "common.cuh"
#include <cmath>

__global__ void relu(const float* __restrict__ x, float* __restrict__ y, int n) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        y[i] = fmaxf(x[i], 0.f);
}

int main() {
    const int n = 1 << 26;                       // 67,108,864 个元素
    size_t bytes = (size_t)n * sizeof(float);    // ≈ 256 MB

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    for (int i = 0; i < n; ++i) h_x[i] = (float)((i % 7) - 3);   // 混合正负

    float *d_x, *d_y;
    CHECK(cudaMalloc(&d_x, bytes));
    CHECK(cudaMalloc(&d_y, bytes));
    CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));

    int block = 256;
    int grid  = (n + block - 1) / block;
    if (grid > 65535) grid = 65535;              // 限制 grid，配合 grid-stride loop

    auto launch = [&]{ relu<<<grid, block>>>(d_x, d_y, n); };
    float ms = bench_ms(20, launch);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int i = 0; i < n; ++i)
        if (fabsf(h_y[i] - fmaxf(h_x[i], 0.f)) > 1e-5f) { bad = 1; break; }

    double moved = 2.0 * bytes;                  // 读 n + 写 n
    printf("ReLU naive | %s\n", bad ? "FAIL" : "PASS");
    report("relu/naive", ms, bandwidth_gbs(ms, moved));

    cudaFree(d_x); cudaFree(d_y);
    free(h_x); free(h_y);
    return 0;
}
