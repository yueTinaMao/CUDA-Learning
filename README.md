# CUDA 算子学习笔记 (cuda-learn)

记录我学习 CUDA GPU 算子（kernel）开发的过程：每个主题一个目录，内含 **示例代码 (.cu)** 与 **学习笔记 (notes.md)**。

## 环境

- 语言：CUDA C/C++ (`nvcc`)
- 平台：Windows / VS（`CUDA Learn/` 是 Visual Studio 工程；本子目录以独立 `.cu` + Makefile 方式练手）
- 编译单个文件：
  ```bash
  nvcc -O3 -arch=sm_80 topics/00-environment-hello/vector_add.cu -o vector_add
  # 或用根目录 Makefile：
  make topic=00-environment-hello src=vector_add
  ```
  > `-arch` 按你的显卡改：`sm_75`(Turing) / `sm_80/86`(Ampere) / `sm_89`(Ada) / `sm_90`(Hopper)。

## 学习路线图

按顺序推进，每完成一项在 `[ ]` 打 `[x]`。

| # | 主题 | 目录 | 关键算子/示例 | 状态 |
|---|------|------|----------------|------|
| 00 | 环境与第一个 kernel | `topics/00-environment-hello` | 向量加法 vector_add | [ ] |
| 01 | 线程 / 块 / 网格索引 | `topics/01-thread-indexing` | grid-stride loop | [ ] |
| 02 | 内存模型（global/shared/constant/register） | `topics/02-memory-model` | — | [ ] |
| 03 | 内存合并访问 coalescing | `topics/03-memory-coalescing` | transpose | [ ] |
| 04 | Shared memory 与 bank conflict | `topics/04-shared-memory` | — | [ ] |
| 05 | 归约 reduction | `topics/05-reduction` | sum / max | [ ] |
| 06 | 矩阵乘法 matmul | `topics/06-matmul` | naive → tiled | [ ] |
| 07 | 流与异步拷贝 streams | `topics/07-streams-async` | pipelining | [ ] |
| 08 | 原子操作 atomics | `topics/08-atomics` | histogram | [ ] |
| 09 | Occupancy 与性能剖析 | `topics/09-occupancy-profiling` | ncu / nsight | [ ] |
| 10 | 综合算子（softmax / conv 等） | `topics/10-capstone` | softmax | [ ] |

## 目录约定

- 每个主题目录固定两件套：
  - `notes.md` — 学到了什么、踩坑、性能观察、待办
  - `*.cu` — 对应示例代码
- 新主题从 `topics/_template/` 复制骨架。
- `PROGRESS.md` 是按日期的学习日志（流水账），路线图看进展、日志看细节。

> 版权提醒：本仓库只放自己的代码与笔记，书籍 PDF、编译产物、VS 缓存均不纳入版本管理（见 `.gitignore`）。
