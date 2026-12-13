# 主题 10：Softmax

> 对应博客：cuda10 · Softmax：原理与优化 — https://dlog.com.cn/posts/cuda10/softmax/

## 目标
- 实现按行 softmax，理解「减 max」的数值稳定性。
- 把主题 05 的块内归约用两次（求 max、求 sum-exp）。
- 认识 softmax 这类「多次遍历 + 归约」算子的访存特征。

## 核心概念
- softmax(x)_i = exp(x_i) / Σ exp(x_j)；直接 exp 易上溢 → 先减行最大值（结果不变）。
- 一行需要：max → sum(exp) → 归一化，三次遍历；用 shared memory 缓存避免重复读 global。
- 一个 block 处理一行：行内需要全局同步（块内归约），行间天然独立（block 间并行）。
- `__expf`（快速近似指数）配合 `--use_fast_math` 是常见做法；精度换速度。

## 文件说明
- `common.cuh` — 计时 / 带宽工具。
- `softmax_rows.cu` — 每块一行、块内两次树形归约的 softmax。

## 在 VS 里跑
双击 `10-softmax.slnx` → Release/x64 → 重新生成 → `Ctrl+F5`。

## 性能 / 观察（自己跑完填）
| 版本 | 耗时(ms) | 带宽(GB/s) | 说明 |
|------|----------|-----------|------|
| softmax |          |           | 每块一行，shared 缓存 |

- 带宽接近 02 的 vec4 水平吗？softmax 也基本是访存受限。
- 若 cols 很大（>blockDim），本实现要改成块内 grid-stride，想想怎么改。

## 踩坑 & 疑问
- [ ] 为什么必须减 max？不减会怎样（构造一个会爆的例子）。
- [ ] `__expf` 与 `expf` 精度差异，校验阈值 1e-3 够不够。
- [ ] 当前 cols 固定 256 = blockDim；通用化需要处理 cols ≠ blockDim。

## 下一步
- 支持任意 cols 的分块 softmax；或做多行/多 block 协同。
- 对比 online-softmax（FlashAttention 里的单遍技巧）思路。
