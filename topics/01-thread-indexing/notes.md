# 主题 01：线程 / 块 / 网格索引

## 目标
- 掌握线程到数据的映射，理解为什么需要 grid-stride loop。

## 核心概念
- 三级索引：`threadIdx` / `blockIdx` / `blockDim` / `gridDim`。
- grid-stride loop：`for (i = tid; i < n; i += blockDim.x*gridDim.x)`
  - 好处：grid 大小与数据规模解耦；小 grid 也能处理超大数组；利于占用率调优。
- block 大小常用 128 / 256 / 512；一个 warp = 32 线程，分支发散代价与 warp 相关。

## 示例代码
- `grid_stride.cu` — 固定 grid 处理 5000 万元素的向量加法。

## 性能 / 观察
- （待填：不同 block/grid 组合下与朴素版 vector_add 的耗时对比）

## 踩坑 & 疑问
- [ ] grid 太小会浪费 GPU；grid 太大只是多几个循环迭代，通常取「填满所有 SM」为下限。

## 下一步
- 主题 02：内存模型，理解 global / shared / register / constant 各自的带宽与延迟。
