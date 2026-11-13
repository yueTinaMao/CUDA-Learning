# 主题 00：环境与第一个 kernel

## 目标
- 跑通一个完整 CUDA 程序：内存分配、传输、kernel 启动、结果校验。
- 确认本机 `nvcc` 可用、`-arch` 与显卡匹配。

## 核心概念
- `<<<grid, block>>>` 启动配置：grid 由 block 组成，block 由 thread 组成。
- 线程全局索引：`int i = blockIdx.x * blockDim.x + threadIdx.x;`
- 边界判断 `if (i < n)`：grid 向上取整后多余线程要屏蔽。
- H2D / D2H 拷贝方向、`cudaDeviceSynchronize` 等待 kernel 结束。

## 示例代码
- `vector_add.cu` — 最经典的向量加法，覆盖了所有基础 API。
- 编译运行：`make topic=00-environment-hello src=vector_add`

## 性能 / 观察
- （待填：记录运行是否 PASS、耗时、用的 arch）

## 踩坑 & 疑问
- [ ] 确认自己的 GPU 对应的 `sm_XX` 架构值。

## 下一步
- 进入 01：grid-stride loop，让 kernel 处理任意规模数据而不受 grid 上限限制。
