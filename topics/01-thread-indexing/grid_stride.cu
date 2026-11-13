// grid_stride.cu — 主题 01：线程/块/网格索引 + grid-stride loop
// 用一个固定大小的 grid 处理任意长度的数组：每个线程跨多个元素，步长为 totalThreads。
//
// 编译运行：  make topic=01-thread-indexing src=grid_stride

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void vec_add_strided(const float* a, const float* b, float* c, int n) {
    // 所有线程总数；作为循环步长，保证与数据规模解耦
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int n = 50'000'000;             // 远大于线程数，交给 stride 循环
    size_t bytes = n * sizeof(float);

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);
    for (int i = 0; i < n; ++i) { h_a[i] = (float)i; h_b[i] = 1.0f; }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes); cudaMalloc(&d_b, bytes); cudaMalloc(&d_c, bytes);
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    int block = 256;
    // grid 不必覆盖全部元素，取「够填满 GPU」即可，例如 SM 数 * 若干 block
    int grid  = 1024;
    vec_add_strided<<<grid, block>>>(d_a, d_b, d_c, n);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);
    printf("c[n-1] = %.1f (期望 %.1f)\n", h_c[n-1], (float)(n-1) + 1.0f);
    printf("%s\n", (h_c[n-1] == (float)(n-1)+1.0f) ? "PASS" : "FAIL");

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
    return 0;
}
