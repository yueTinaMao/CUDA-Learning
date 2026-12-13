# 主题 12：Scan（并行前缀和）

> 对应博客：cuda13 · Scan：并行前缀和 — https://dlog.com.cn/posts/cuda13/scan/

## 目标
- 理解前缀和（prefix sum）及其并行化：Hillis-Steele vs Blelloch。
- 建立「scan 是 reduce 的反向」直觉：reduce 多对一、scan 一对多扩散。
- 认识多步 `__syncthreads` 与 ping/pong 双缓冲。

## 核心概念
- exclusive scan：out[i] = Σ a[0..i-1]（不含自身）；inclusive 含自身。
- Hillis-Steele（work-efficient? 否，是 work-inefficient 但规整）：每步 `q[i]=p[i]+p[i-d]`，d=1,2,4…，log2(n) 步。O(n log n) 工作、O(log n) 深度。
- Blelloch：上归约 + 下传播，O(n) 工作、O(log n) 深度，更省但更复杂。
- ping/pong 双缓冲：避免读写同一数组，需要每步同步。
- 单块版只处理 n ≤ 1024；大规模要「分块 scan + 块偏移回加」三段法。

## 文件说明
- `common.cuh` — 计时 / 带宽工具。
- `scan_prefix_sum.cu` — 单块 Hillis-Steele exclusive scan。

## 在 VS 里跑
双击 `12-scan.slnx` → Release/x64 → 重新生成 → `Ctrl+F5`。

## 性能 / 观察（自己跑完填）
| 版本 | 耗时(ms) | 带宽(GB/s) | 说明 |
|------|----------|-----------|------|
| scan |          |           | 单块 Hillis-Steele |

- 注意：scan 有 log2(n) 次全块 `__syncthreads`，同步开销明显，带宽通常低于 element-wise。
- 单块版 n=1024 很小，主要看正确性和同步结构，不是看带宽。

## 踩坑 & 疑问
- [ ] 为什么需要 ping/pong 两块 shared？原地做会怎样（数据竞争）。
- [ ] inclusive → exclusive 的转换：out[0]=0, out[i]=inclusive[i-1]。
- [ ] 扩展到 n > 1024：分块局部 scan → 归约各块和 → 块间 scan → 回加偏移。

## 下一步
- 实现三段式多块 scan 处理大数组。
- 对比 Blelloch（work-efficient）与 Hillis-Steele 的步数/工作量。
