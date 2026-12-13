# 主题 05：Reduce（归约）

> 对应博客：
> - cuda08 · Reduce：实现与优化 — https://dlog.com.cn/posts/cuda08/reduce01/
> - cuda09 · Reduce：CUB 源码解析 — https://dlog.com.cn/posts/cuda09/cub/

## 目标
- 掌握并行归约：把「多对一」的求和/求最大变成树形结构。
- 理解为什么「逐元素 atomicAdd」慢、块内归约快。
- 巩固 shared memory + `__syncthreads` + 避免分支发散。

## 核心概念
- 归约 = 折叠：n 个值 → 1 个值。串行是 O(n)，并行靠**树形**把深度降到 O(log n)。
- shared memory 树形归约：`for (s = blockDim/2; s>0; s>>=1) if (tid<s) s[tid]+=s[tid+s];`
- 每块只 atomicAdd 一次：把原子操作次数从 n 降到 grid（≈1024），大幅减少争用。
- grid-stride + 先局部累加：每线程先串加多个元素再进树，减少块数、提高算术强度。
- 分支发散：前半段线程活跃、后半闲置，是树形归约的固有代价（可用「相邻配对」缓解）。

## 文件说明
- `common.cuh` — 计时 / 带宽工具（与 02 一致）。
- `reduce_blockwise.cu` — 单 main：naive 逐元素 atomic vs 块内树形归约。

## 在 VS 里跑
双击 `05-reduction.slnx` → Release/x64 → 重新生成 → `Ctrl+F5`。

## 性能 / 观察（自己跑完填）
| 版本 | 耗时(ms) | 带宽(GB/s) | 相对 naive | 说明 |
|------|----------|-----------|-----------|------|
| reduce/naive      |          |           | 1.0×      | 每元素 atomicAdd |
| reduce/blockwise  |          |           |           | 块内树形 + 每块 1 次 atomic |

- 为什么 blockwise 快这么多？瓶颈在什么？
- 数据全为 1.0（和 = 2^24，float 精确）。若换成随机值，float 累加误差会怎样？想想 double 累加 / Kahan。

## 踩坑 & 疑问
- [ ] `atomicAdd(out, ...)` 前必须把 out 清零（cudaMemset），否则结果错。
- [ ] 块内树形归约要求 blockDim 是 2 的幂（这里 256）。
- [ ] 想再快：每线程先 grid-stride 串加、或用 warp shuffle（`__shfl_down_sync`）省 shared。

## 下一步
- 读 cuda09：CUB 的 DeviceReduce 怎么做到极致（多阶段、tile、向量化）。
- 加一个 warp-shuffle 版对比 shared-memory 版。
