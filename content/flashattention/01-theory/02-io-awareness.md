---
title: "IO 感知与 GPU 内存层次结构"
description: "从显式前向的 132 MiB 逻辑读写量计算算术强度，利用 A100 的 Roofline 估算吞吐上界。"
weight: 2
---

普通的三步实现把分数和概率矩阵写回显存；FlashAttention 分块计算并在片上消费它们。本章分别估算额外存储、内存传输量与两次矩阵乘的 FLOPs，说明三者如何随序列长度变化。

---

## 1. GPU 内存层次结构

本章始终以单头、等长稠密注意力为例。设 N=4096、头维 d=128，输入、输出及中间分数与概率按 FP16 计。若必须写回中间结果，显存究竟要传多少字节？

### 1.1 四级内存层次

| 层次 | 资源范围 | 本例数据 |
| --- | --- | --- |
| 寄存器 | 每个线程使用，受每个 SM 的寄存器预算限制 | 行内累计值 |
| 共享内存 | 分给驻留线程块 | 当前 KV 块 |
| L2 | 多个 SM 共享 | 可被再次访问的数据行 |
| HBM | 整张设备 | 完整的输入和输出 |

#### Register File - 寄存器文件

每个线程使用自己的寄存器，整个 SM 的寄存器总量有限。例如，一个线程需要更多输出累加器，就可能减少同时驻留的线程数。

#### SRAM - 共享内存 / L1 Cache

共享内存能显式存放 K 和 V 的局部块。A100 的 L1 与共享内存合用的容量，不能全部计作可分给块的共享内存。[Ampere 调优指南](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) 给出 A100 每个 SM 可用共享内存上限 164 KB。

#### L2 Cache

多个 SM 再次请求相同数据时，L2 命中可以减少真实 HBM 访问。下面先统计程序需要读写哪些数组，硬件计数器可能给出不同的字节数。

#### HBM - 高带宽内存

本例以整卡 HBM 为全局数据来源。只按容量能否装下整个工作集，并不能说明计算单元要等多久。

### 1.2 分块工作集

一个线程块能使用的共享内存受所在 SM 和启动配置约束。整卡显存容量则由所有 SM 共享。选择 tile 时需要给 Q/K/V、部分结果和流水缓冲留出空间；真正被省掉的带宽来自同一 tile 在片上被消费，而不是把整卡的显存容量与单个 SM 的容量相除。

## 2. 计算强度与 Roofline 模型

### 2.1 算术强度

算术强度 (Arithmetic Intensity) 是衡量一个操作是计算密集型还是内存密集型的关键指标：

$$
\text{Arithmetic Intensity} = \frac{\text{FLOPs (浮点运算数)}}{\text{Bytes Transferred (内存传输字节数)}}
$$

单位为 FLOP/B。结合硬件峰值，这一比值可以估算计算和传输各自给出的吞吐上界。

### 2.2 Roofline 模型

Roofline 模型是分析 GPU 程序性能上界的经典方法。其核心思想是：每个操作的实际吞吐量受限于两个上界中较低的那个。

{{< mechanism "fa-roofline" >}}

以下 Roofline 估算采用 A100 80 GB SXM 的近似带宽和 FP16 稠密 Tensor Core 峰值。[A100 规格](https://www.nvidia.com/en-us/data-center/a100/)

- **FP16 峰值算力**: 312 TFLOPS
- **HBM 带宽**: 2.0 TB/s
- **ops:byte ratio**: $\frac{312 \times 10^{12}}{2 \times 10^{12}} \approx 156$ FLOPs/Byte

这意味着：
- 当一个操作的算术强度 **< 156** 时，该模型给出的上界由 HBM 带宽决定
- 当一个操作的算术强度 **> 156** 时，该模型给出的上界由峰值算力决定

### 2.3 标准 Attention 各操作的算术强度分析

为避免把元素数误当成字节数，下面将每个 FP16 元素都按 2 字节计算。每个乘加记两次浮点操作。

| 计算 | 主要浮点运算数 | 对应输入输出的逻辑字节数 |
| --- | --- | --- |
| QKᵀ | 2N²d | 4Nd + 2N² |
| 逐行 softmax | 取最大、指数、求和、除法 | 4N² |
| PV | 2N²d | 2N² + 4Nd |

两次矩阵乘分别约为 120.5 FLOP/B。估算整个三步前向时，若只在分子计两次矩阵乘，而分母包含 softmax 的读写，约为 62 FLOP/B。指数、比较、同步等成本不在此估算内，不能由上界推导实际耗时。

> 关键发现: 在这个逐算子实现中，softmax 要单独读写分数矩阵。两次矩阵乘是否受带宽限制，还取决于实际的头维度、尺寸和设备的算力带宽比。

---

## 3. 标准 Attention 的 IO 瓶颈分析

### 3.1 逐步内存访问分析

标准 Attention 的计算按照三个独立的 kernel 依次执行，每个 kernel 都需要从 HBM 读取输入并将结果写回 HBM。

{{< trace >}}
title: "三次操作怎样读写中间矩阵"
actors: ["HBM", "QK", "softmax", "PV"]
steps:
  - {from: 0, to: 1, label: "读取 Q、K · 2 MiB", detail: "两个 4096×128 的 FP16 张量。"}
  - {from: 1, to: 0, label: "写 S · 32 MiB", detail: "分数为 4096×4096。"}
  - {from: 0, to: 2, label: "读 S · 32 MiB", detail: "下一次调用按行归一化。"}
  - {from: 2, to: 0, label: "写 P · 32 MiB", detail: "概率矩阵同样大。"}
  - {from: 0, to: 3, label: "读 P、V · 33 MiB", detail: "32 MiB 的概率与 1 MiB 的 V。"}
  - {from: 3, to: 0, label: "写 O · 1 MiB", detail: "合计 132 MiB，未扣除缓存命中。"}
{{< /trace >}}

### 3.2 详细 IO 统计

以 FP16（每个元素 2 字节）为例，详细统计每一步的 HBM 访问量：

**Step 1: $S = QK^T$**

| 方向 | 数据 | 元素数 | 字节数 |
|------|------|--------|--------|
| 读取 | $Q$ | $N \times d$ | $2Nd$ |
| 读取 | $K$ | $N \times d$ | $2Nd$ |
| 写回 | $S$ | $N \times N$ | $2N^2$ |
| **合计** | | | $4Nd + 2N^2$ |

**Step 2: $P = \text{softmax}(S)$**

| 方向 | 数据 | 元素数 | 字节数 |
|------|------|--------|--------|
| 读取 | $S$ | $N \times N$ | $2N^2$ |
| 写回 | $P$ | $N \times N$ | $2N^2$ |
| **合计** | | | $4N^2$ |

**Step 3: $O = PV$**

| 方向 | 数据 | 元素数 | 字节数 |
|------|------|--------|--------|
| 读取 | $P$ | $N \times N$ | $2N^2$ |
| 读取 | $V$ | $N \times d$ | $2Nd$ |
| 写回 | $O$ | $N \times d$ | $2Nd$ |
| **合计** | | | $2N^2 + 4Nd$ |

**总 HBM 访问量**:

$$
\text{Total IO} = (4Nd + 2N^2) + 4N^2 + (2N^2 + 4Nd) = 8Nd + 8N^2 \text{ bytes}
$$

当 $N \gg d$ 时，$N^2$ 项占主导地位：

$$
\text{Total IO} \approx 8N^2 \text{ bytes}
$$

### 3.3 数值实例

取单头、单条序列 `N=4096`、`d=128`，所有输入、输出与 S/P 均按 FP16 计算。此处按三步算子各自读写一次必要数组计数，未模拟 cache 或 kernel 的实际访存事务。

| 数据 | 单个数组 | 逻辑读写量 |
|---|---:|---:|
| Q、K、V、O | 每个 1 MiB | 三次读入，一次写回，共 4 MiB |
| S、P | 每个 32 MiB | 每个数组各一次写入、一次读回，共 128 MiB |
| 合计 | | 132 MiB，即 138,412,032 字节 |

若把这些字节全部按十进制 2 TB/s 从 HBM 传输，需要约 0.069 ms；两次矩阵乘约为 8.59 GFLOPs，按 312 TFLOPs/s 计算约 0.028 ms。这两个商是在给定假设下估算的时间尺度。实际延迟还取决于缓存命中、启动开销、并行度与各步能达到的吞吐。

### 3.4 中间矩阵 - 问题的根源

标准 Attention 的核心问题在于 $N \times N$ 的中间矩阵 $S$ 和 $P$：

1. **内存占用**: 当 $N = 8192$ 时，单个注意力头的 $S$ 矩阵就需要 $8192^2 \times 2 = 128$ MiB。多头注意力下（如 32 个头），仅这一类中间矩阵就需要 4 GiB
2. **HBM 往返**: $S$ 和 $P$ 各自需要一次写入和一次读取，贡献了总 IO 的大部分
3. **二次增长**: 随着序列长度增长，IO 量以 $O(N^2)$ 的速度增加，而有效计算（最终输出 $O$）仅需 $O(Nd)$ 的存储

---

## 4. Flash Attention 的 IO 优化思路

### 4.1 核心思想

Flash Attention 的核心思想可以用一句话概括：

> **永远不要在 HBM 中物化完整的 $N \times N$ 注意力矩阵。**

取而代之的是，将计算分块 (tiling) 到 SRAM 中完成，每个分块的大小恰好能放入 SRAM，通过在线算法 (online algorithm) 逐块累积最终结果。

### 4.2 分块策略

将 $Q$、$K$、$V$ 沿序列维度分块：

- $Q$ 分成 $T_r = \lceil N / B_r \rceil$ 个块，每块大小 $B_r \times d$
- $K, V$ 分成 $T_c = \lceil N / B_c \rceil$ 个块，每块大小 $B_c \times d$

分块时，Q、K、V、局部分数和输出累加器所需的空间共同决定可用块大小。论文用可存储的标量个数表示片上容量 $M$；实际内核还需按对应 dtype 的字节数、流水级数与线程布局计算。

### 4.3 IO 复杂度对比

{{< trace >}}
title: "固定一个 Q 行块时，谁读写 HBM"
actors: ["HBM", "共享内存", "计算组"]
steps:
  - {from: 0, to: 1, label: "装入 Q、KV0", detail: "这里只追一个 Q 行块，假设它看见两块 KV。"}
  - {from: 1, to: 2, label: "消费 KV0", detail: "得到第一份行最大值、指数和与加权和。"}
  - {from: 0, to: 1, label: "装入 KV1", detail: "分数块空间可以复用。"}
  - {from: 1, to: 2, label: "消费 KV1", detail: "对齐旧统计量，加入新贡献。"}
  - {from: 2, to: 0, label: "归一化，写回 O", detail: "最终写回当前行块，省略局部数据重排。"}
{{< /trace >}}

图中只计一个 Q 行块。若一共有 T 个这样的行块，每块都遍历完整的 K 和 V，则按本例形状、忽略缓存复用，逻辑传输为 Q 和 O 的 2 MiB 加 T 次 K、V 的 2 MiB。

### 4.4 论文中的访问次数

在 FA1 论文的两级存储模型中，以元素数为单位，序列长度为 $N$，head dimension 为 $d$，片上容量满足 $d \le M \le Nd$。显式三步前向需要 $\Theta(Nd+N^2)$ 次 HBM 元素访问。论文算法选择 $B_c=\Theta(M/d)$，依次处理 K/V 块；每个 K/V 块只载入一次，但每一轮都要扫描 Q 和部分输出，因此总访问量为 $\Theta(Nd+Nd\lceil N/B_c\rceil)=\Theta(N^2 d^2/M)$。[FA1 论文定理 2 及其证明](https://arxiv.org/abs/2205.14135)

完整 S/P 矩阵消失，使额外驻留显存随行数线性增长；经 HBM 搬运的累计数据还包含反复扫描的块。只有当 $M$ 与整个 $N \times d$ 矩阵同阶时，上式才退化到 $\Theta(Nd)$。仅给出 $N=4096,d=128$ 无法推出实测流量和加速倍数。比较实际内核用 profiler 的 DRAM 读写字节与端到端时间，分别记录两项。

### 4.6 为什么 IO 减少不影响计算正确性

Flash Attention 的数学输出与标准 Attention 在实数算术中一致（bit-exact，排除浮点重结合误差）。它减少的仅仅是不必要的 HBM 往返：

1. 中间矩阵 $S$ 和 $P$ 从未完整写入 HBM，而是在 SRAM 中即时计算、即时使用
2. 通过在线 softmax 算法（详见下一篇），每个分块的局部 softmax 统计量可以正确地合并为全局结果
3. 在实数运算中，两种方法的输出 $O$ 等价。实际浮点结果可能因舍入而略有不同。

---

## 5. A100 vs H100 内存参数对比

不同代际 GPU 的内存层次结构差异直接影响 Flash Attention 的实现策略和性能表现。

### 5.1 硬件参数对比

| 参数 | A100 (SM80) | H100 (SM90) | 变化 |
|------|-------------|-------------|------|
| HBM 容量 | 80 GB (HBM2e) | 80 GB (HBM3) | - |
| HBM 带宽 | 2.0 TB/s | 3.35 TB/s | +67.5% |
| L2 Cache | 40 MB | 50 MB | +25% |
| 共享内存上限 / SM | 164 KB | 228 KB | 约 +39% |
| Register File / SM | 256 KB | 256 KB | - |
| SM 数量 | 108 | 132 | +22.2% |
| FP16 Tensor Core 算力 | 312 TFLOPS | 990 TFLOPS | +217% |
| ops:byte ratio | ~156 | ~296 | +90% |
| TMA (Tensor Memory Accelerator) | 不支持 | 支持 | 新增 |

### 5.2 对 Flash Attention 的影响

单个 SM 的共享内存上限由 164 KB 增到 228 KB，给更大的 tile 或更多缓冲级留出了空间，但还要检查每个块的用量与寄存器限制。[Hopper 调优指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) 同时列出了这些约束。TMA 可以在计算当前块时搬入后续数据，实际重叠取决于同步与消费者的工作量。

### 5.3 Roofline 对比

用表里的 80 GB SXM 示例峰值，A100 的拐点约为 156 FLOP/B，H100 约为 296 FLOP/B。本例三步前向的逻辑强度约为 62 FLOP/B，处于两条模型曲线的带宽侧。若换成实际 HBM 流量或不同的内核，计算强度也要重算。比较两代硬件的收益仍需同样输入下的执行记录。

---

## 回到一次前向

把额外存储、IO 复杂度和实测时间分开看：分块不需要将完整 S/P 存入 HBM；tile 能留在片上的时间决定了还要重复搬运哪些输入；kernel 的持续时间同时受内存、计算和同步限制。用[两块在线 softmax](/flashattention/02-core-algorithm/01-online-softmax/)可单独验证数学结果。

## 参考文献

1. Dao, T. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
2. Dao, T. (2023). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*.
3. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM.
4. NVIDIA. (2022). *NVIDIA A100 Tensor Core GPU Architecture Whitepaper*.
5. NVIDIA. (2023). *NVIDIA H100 Tensor Core GPU Architecture Whitepaper*.

---

## 导航

- 上一篇：[Standard Attention 数学推导](/flashattention/01-theory/01-standard-attention/)
- 下一篇：[Flash Attention 理论推导](/flashattention/01-theory/03-flash-attention-theory/)
- [返回目录](/flashattention/00-overview/overview/)
