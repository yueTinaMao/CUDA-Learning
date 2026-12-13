# 学习日志

按日期倒序记录。条目模板：

```
## YYYY-MM-DD  — <主题/章节>
- 做了什么：
- 学到 / 结论：
- 踩坑：
- 下一步：
```

---

## 2026-12-10 — 02 Element-wise + VS 工程

- 做了什么：搭好 `topics/02-element-wise/` 脚手架（`common.cuh` 计时/带宽工具、`relu_bench.cu` 单 main 跑 naive vs float4 对比、`relu.cu`/`relu_vec4.cu` 命令行版），并新建独立 VS 工程 `02-element-wise.slnx/.vcxproj`（CUDA 13.3 + v145，Debug/Release x64）。
- 学到 / 结论：
  - element-wise 是访存受限(memory-bound)算子，用 GB/s 比 ms 更能说明问题。
  - 一个 VS 项目 = 一个 exe = 只能有一个 `main`；多版本要么合并成单 main，要么「从生成中排除」其一，要么分项目。
  - 测性能必须用 **Release**：Debug 下 nvcc 带 `-G`、主机 `/Od`，会关掉 GPU 优化，带宽数字失真。
- 踩坑：
  - **中文注释 + Windows 代码页 936 的编码坑**：源码存成「UTF-8 无 BOM」时，nvcc/MSVC 按 GBK 解释字节，行尾全角字符（如「。」= `E3 80 82`）的尾字节会和换行符 `0A` 拼成一个 GBK 汉字，**吞掉换行**，导致下一行代码（如 `template <typename Launch>`）被当注释吃掉，报「identifier 未定义」这类莫名错误。
    - 解法：源文件另存为 **UTF-8 with BOM**（开头 `EF BB BF`），工程再加 `/utf-8`（CudaCompile 用 `-Xcompiler=/utf-8`）消掉 NVIDIA 头文件的 C4819。
    - 记忆点：Windows 中文环境下，源码里的中文注释务必「UTF-8 with BOM」；Linux/macOS 不会遇到。
  - 一度误判为 `std::function` 不能装带 `<<<>>>` 的 lambda，实际元凶是上面的编码问题（不过 `bench_ms` 仍改成模板接收 lambda，更稳妥）。
- 下一步：切 Release 重新生成并运行 `relu_bench`，把 naive/vec4 的 GB/s 填进 `topics/02-element-wise/notes.md` 对比表，算达到理论带宽的百分比。

---

## 2026-11-13 — 建立仓库

- 做了什么：初始化 `cuda-learn` 仓库，规划学习路线图与分主题结构，放入 00 环境示例。
- 学到 / 结论：路线图见 `README.md`。
- 下一步：跑通 `vector_add`，进入 01 线程索引 (grid-stride loop)。
