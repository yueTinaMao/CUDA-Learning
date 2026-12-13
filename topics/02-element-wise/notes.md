# 主题 02：Element-wise 算子

> 对应博客：
> - cuda05 · Element-wise：原理与实现 — https://dlog.com.cn/posts/cuda05/element\_wise/
> - cuda07 · Element-wise：OneFlow 源码解析 — https://dlog.com.cn/posts/cuda07/one\_flow/

## 目标

* 理解 element-wise（逐元素）算子的共性：输出与输入同形状，元素之间无依赖。
* 建立「访存受限(memory-bound)」直觉：这类算子算力过剩、瓶颈在显存带宽。
* 用「朴素版 vs 向量版」跑出一条最直观的优化曲线。

## 核心概念

* 逐元素独立 → 天然可并行，索引/坐标映射是第一要务（回顾主题 01 的 grid-stride loop）。
* 合并访问(coalescing)：相邻线程访问相邻地址，才能吃满带宽。
* 向量访存：`float4` 一次搬 16 字节，减少访存指令、提高每条事务利用率。
* 带宽 vs 耗时：同一份数据「读一遍 + 写一遍」，用 GB/s 衡量比用 ms 更本质。
* `\_\_restrict\_\_`：告诉编译器指针不重叠，便于优化。

## 文件说明

* `common.cuh` — 错误检查 / cudaEvent 计时 / GB/s 计算，所有版本复用。
* `relu\_bench.cu` — **单 main 基准**：一个程序里跑 naive + vec4，直接打印带宽对比。VS 工程用的就是它。
* `relu.cu` / `relu\_vec4.cu` — 两个独立可执行版本（各带 main），供命令行分别编译对比用；**不要同时加进同一个 VS 项目**（main 会冲突）。
* `02-element-wise.slnx` / `.vcxproj` — 本地 VS 工程（已被 `.gitignore` 排除，不进 git）。

## 在 Visual Studio 里跑（推荐）

1. 双击 `02-element-wise.slnx` 打开。
2. 配置选 **Release / x64**（⚠️ Debug 下 nvcc 带 `-G`、主机 `/Od`，会关掉 GPU 优化，带宽失真）。
3. 右键项目 → 设为启动项目 → `Ctrl+F5` 运行。
4. 控制台会输出 naive 与 vec4 两行 `ms / GB/s` 和加速倍数。

> 命令行方式（VS Code / 终端）：`make topic=02-element-wise src=relu\_bench`

## 性能 / 观察（Release / x64，原生 sm\_120，--use\_fast\_math）

数据规模：n = 67,108,864（256 MB 输入 + 256 MB 输出），20 次取平均。
本机 GPU：RTX 5060（Blackwell，sm\_120），8GB GDDR7 / 128-bit / 28Gbps → **理论峰值 ≈ 448 GB/s**。

|版本|耗时(ms)|带宽(GB/s)|相对朴素版|占理论峰值|
|-|-|-|-|-|
|relu/naive|2.0677|259.6|1.00×|\~58%|
|relu/vec4|1.5796|339.9|1.31×|\~76%|

* 两个版本都 **PASS**，差异全在带宽。
* 朴素版已 259.6 GB/s：标量 float、相邻线程访问相邻地址，**本来就合并访问**，所以不慢。
* vec4 339.9 GB/s（1.31×）：访存指令减到 1/4、每线程搬 16 字节。element-wise 这种已合并算子，向量化收益通常 1.2–1.5×，符合预期。
* **关键观察**：把编译目标从 sm\_75(PTX JIT) 换成原生 sm\_120，带宽几乎没变（339.4→339.9）。说明这是**访存受限**——上限由显存带宽决定，不由指令质量决定。
* 达到理论 \~76%：STREAM 类访存基准能到峰值的 70–85% 就算正常，没到顶是因为写回、占用率、launch 开销等。

## 踩坑 \& 疑问（三遍法第二遍「关 AI 裸写」时记这里）

* \[ ] float4 版本为什么要求 n 是 4 的倍数、指针要对齐？不满足会怎样？
* \[ ] grid 上限 65535 是我图省事设的，实际可以更大——想想怎么改回完整覆盖。
* \[ ] 朴素版和向量版结果都要 PASS，带宽差异才是重点。
* \[ ] VS 里若报找不到 `CUDA 13.3.props`：确认 CUDA Toolkit 安装时勾选了「Visual Studio Integration」。
* \[ ] 中文注释务必存成「UTF-8 with BOM」，否则代码页 936 会吞换行（详见 PROGRESS.md 2026-12-10）。
* \[ ] 工程默认 gencode 是 sm\_75，但本机是 sm\_120：不一致时靠 PTX JIT 也能跑，但应把 CodeGeneration 改成实际架构（详见 PROGRESS.md）。

## 下一步

* 想再逼近峰值：试更大 n、调 block/grid、或用非临时写(st.global.cs)减少写回开销。
* 读 cuda07：OneFlow 是怎么组织这类逐元素算子的（模板/注册/多后端）。
* 再实现一个 element-wise（如 GELU / 缩放 scale），复用 common.cuh 直接对比。

