# 主题 11：Normalization（LayerNorm）

> 对应博客：
> - cuda11 · Normalization：原理与方法 — https://dlog.com.cn/posts/cuda11/norm/
> - cuda12 · Normalization：实现与优化 — https://dlog.com.cn/posts/cuda12/norm/

## 目标
- 实现 LayerNorm，理解与 BatchNorm 的区别（归一化维度不同）。
- 复用块内归约：一趟求 mean、一趟求 var（两趟，或 Welford 单趟）。
- 认识 Transformer 里高频访存算子的形态。

## 核心概念
- LayerNorm：对每个样本的特征维（每行）做归一化，batch 维无关；BatchNorm 则跨样本按特征归一。
- 公式：out = (x - mean) / sqrt(var + eps) * w + b；eps 防除零。
- 两趟法：先 Σx 求 mean，再 Σ(x-mean)^2 求 var；也可 Welford 单趟更稳。
- 一个 block 一行：行内两次块归约，行间并行；与 softmax 结构几乎一样。
- `rsqrtf` 快速求 1/sqrt。

## 文件说明
- `common.cuh` — 计时 / 带宽工具。
- `layernorm.cu` — 每块一行的 LayerNorm（含 weight/bias 仿射）。

## 在 VS 里跑
双击 `11-normalization.slnx` → Release/x64 → 重新生成 → `Ctrl+F5`。

## 性能 / 观察（自己跑完填）
| 版本 | 耗时(ms) | 带宽(GB/s) | 说明 |
|------|----------|-----------|------|
| layernorm |          |           | 每块一行，两趟块归约 |

- 和 softmax 带宽对比如何？两者都是「读一遍 + 块归约 + 写一遍」。
- 两趟 vs 单趟(Welford)：访存次数、数值稳定性差异。

## 踩坑 & 疑问
- [ ] 校验阈值这里放宽到 1e-2，因为 float 累加 256 个平方和误差较大——想想用 double 累加更准。
- [ ] cols 固定 256；通用化要处理任意 hidden size（分块 + 跨块归约）。
- [ ] BatchNorm 需要跨样本统计（推理用 running mean/var），结构不同。

## 下一步
- 支持任意 cols 的分块 LayerNorm；对比 RMSNorm（LLaMA 用的，省掉减 mean）。
