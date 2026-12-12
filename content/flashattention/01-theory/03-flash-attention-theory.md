---
title: "Flash Attention 核心理论"
description: "用 64 维的容量反例核对选块，推导在线 softmax，并列比较两种循环顺序。"
weight: 3
---

一行注意力的最终结果是一个加权平均。把这一行切成几个小块，困难在于后面的块可能出现更高的分数，这时前面所有权重的尺度都要改。先看内存限制，再用[两块数值例子](/flashattention/02-core-algorithm/01-online-softmax/)对照公式。

## 目录

- [1. 问题背景 - 为什么需要 Flash Attention](#1-问题背景---为什么需要-flash-attention)
- [2. 分块（Tiling）策略](#2-分块tiling策略)
- [3. Online Softmax 理论推导](#3-online-softmax-理论推导)
- [4. 完整算法伪代码](#4-完整算法伪代码)
- [5. 内存复杂度分析](#5-内存复杂度分析)
- [6. IO 复杂度分析](#6-io-复杂度分析)
- [7. Flash Attention v1 vs v2 的关键改进](#7-flash-attention-v1-vs-v2-的关键改进)

---

## 1. 问题背景 - 为什么需要 Flash Attention

标准 Self-Attention 的计算过程如下：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right) V
$$

其中 $Q, K, V \in \mathbb{R}^{N \times d}$，$N$ 为序列长度，$d$ 为 head dimension。

标准实现的核心瓶颈在于：中间矩阵 $S = QK^T \in \mathbb{R}^{N \times N}$ 和注意力权重矩阵 $P = \text{softmax}(S) \in \mathbb{R}^{N \times N}$ 需要完整地在 HBM（高带宽显存）中实例化。当 $N$ 很大时（如 $N = 16384$），这两个矩阵各占据 $N^2$ 的存储空间，导致：

1. **内存占用过高**：$O(N^2)$ 的显存占用使得长序列训练受限
2. **HBM 访问成为瓶颈**：GPU 的计算能力（FLOPS）远超内存带宽，Attention 运算是 **memory-bound** 的
3. **无法利用快速 SRAM**：标准实现在 HBM 和 SRAM 之间产生大量数据搬运

Flash Attention 的核心思想是：**通过分块计算（Tiling）和在线 Softmax（Online Softmax）算法，避免实例化完整的 $N \times N$ 注意力矩阵，将所有中间计算保持在 GPU 的片上 SRAM 中，从而大幅减少 HBM 访问次数。**

---

## 2. 分块（Tiling）策略

### 2.1 基本思想

分块策略的核心是将大矩阵的计算拆分为小块，使每个小块能够完全驻留在 GPU 的 SRAM 中。具体做法如下：

- 将 $Q \in \mathbb{R}^{N \times d}$ 按行分为 $T_r = \lceil N / B_r \rceil$ 个块，每块 $Q_i \in \mathbb{R}^{B_r \times d}$
- 将 $K, V \in \mathbb{R}^{N \times d}$ 按行分为 $T_c = \lceil N / B_c \rceil$ 个块，每块 $K_j \in \mathbb{R}^{B_c \times d}$，$V_j \in \mathbb{R}^{B_c \times d}$
- 其中 $B_r$ 和 $B_c$ 为块大小，需要满足 SRAM 容量限制

### 2.2 分块计算过程

对于第 $i$ 个 Q 块，我们依次遍历所有 K、V 块，计算局部注意力分数：

$$
S_{ij} = Q_i \cdot K_j^T / \sqrt{d} \in \mathbb{R}^{B_r \times B_c}
$$

**关键观察**：$S_{ij}$ 的尺寸仅为 $B_r \times B_c$，远小于完整的 $N \times N$ 矩阵。只要块大小选取合理，$S_{ij}$ 可以完全放入 SRAM 中进行计算，而无需写回 HBM。

### 2.3 块大小的选取

用一个理想模型估算容量。设 M 表示能容纳的等宽标量个数，先只算下面五项。真实内核还要区分精度、寄存器与共享内存，并考虑对齐、多级缓冲和行统计。

| 数据 | 尺寸 | 存储量 |
|------|------|--------|
| $Q_i$ 块 | $B_r \times d$ | $B_r \cdot d$ |
| $K_j$ 块 | $B_c \times d$ | $B_c \cdot d$ |
| $V_j$ 块 | $B_c \times d$ | $B_c \cdot d$ |
| $S_{ij}$ 块 | $B_r \times B_c$ | $B_r \cdot B_c$ |
| $u_i$ 累加器 | $B_r \times d$ | $B_r \cdot d$ |

因此需要满足：

$$
2 B_r d + 2 B_c d + B_r B_c \leq M
$$

论文中以 $M/(4d)$ 的量级选列宽，适于分析渐近开销。直接取整不能保证满足上面的五项预算。设 $d=64$，$M=16384$，先取 $B_c=64$，留给行块的空间最多支持 $\lfloor(M-2B_cd)/(2d+B_c)\rfloor=42$ 行。

| 行 × 列 | Q 和输出 | K 和 V | 分数块 | 合计 |
| --- | --- | --- | --- | --- |
| 64 × 64 | 8192 | 8192 | 4096 | 20480，超出 |
| 32 × 64 | 4096 | 8192 | 2048 | 14336，满足 |

这里仅检验不等式。具体设备能启动哪些分块，继续看[调度与分块](/flashattention/02-core-algorithm/02-tiling-strategy/)。

### 2.4 分块计算示意图

观察 Q 的同一个行块：每读入一对 K/V 块，只更新这两行的统计量与输出累加器。

{{< mechanism "fa-tile-scan" >}}

这个 Q-outer 示例中，每个 Q 行块只需为自己保存最大值、指数和和向量累加器。训练时还可写出 LSE 供反向重建概率。

---

## 3. Online Softmax 理论推导

分块策略面临的核心挑战是：**Softmax 需要知道整行所有元素的最大值和归一化因子，但我们只能逐块处理数据。** Online Softmax 算法通过增量更新解决了这个问题。

### 3.1 标准安全 Softmax

对于向量 $\mathbf{x} = (x_1, x_2, \ldots, x_N)$，标准的数值稳定 Softmax 为：

$$
m = \max(x_1, x_2, \ldots, x_N)
$$

$$
l = \sum_{i=1}^{N} \exp(x_i - m)
$$

$$
\text{softmax}(x_i) = \frac{\exp(x_i - m)}{l}
$$

减去最大值 $m$ 是为了防止指数运算溢出。但该计算需要**三次遍历**数据：一次求 $m$，一次求 $l$，一次求最终结果。

### 3.2 两块情形的推导

考虑将 $\mathbf{x}$ 分为两个块 $\mathbf{x}^{(1)} = (x_1, \ldots, x_B)$ 和 $\mathbf{x}^{(2)} = (x_{B+1}, \ldots, x_{2B})$。

**第一块的局部统计量：**

$$
m_1 = \max(x_1, \ldots, x_B), \quad l_1 = \sum_{i=1}^{B} \exp(x_i - m_1)
$$

$$
O_1 = \text{diag}\left(\frac{1}{l_1}\right) \sum_{i=1}^{B} \exp(x_i - m_1) \cdot v_i
$$

**第二块的局部统计量：**

$$
m_2 = \max(x_{B+1}, \ldots, x_{2B}), \quad l_2 = \sum_{i=B+1}^{2B} \exp(x_i - m_2)
$$

$$
O_2 = \text{diag}\left(\frac{1}{l_2}\right) \sum_{i=B+1}^{2B} \exp(x_i - m_2) \cdot v_i
$$

**合并两块：**

全局最大值为：

$$
m = \max(m_1, m_2)
$$

全局归一化因子需要将两块的局部归一化因子"对齐"到同一个最大值：

$$
l = \exp(m_1 - m) \cdot l_1 + \exp(m_2 - m) \cdot l_2
$$

**推导过程**：第一块中 $\exp(x_i - m_1)$ 需要转换为 $\exp(x_i - m)$，利用恒等式：

$$
\exp(x_i - m) = \exp(x_i - m_1) \cdot \exp(m_1 - m)
$$

因此：

$$
\sum_{i=1}^{B} \exp(x_i - m) = \exp(m_1 - m) \cdot \sum_{i=1}^{B} \exp(x_i - m_1) = \exp(m_1 - m) \cdot l_1
$$

全局输出同样需要重新校正：

$$
O = \frac{\exp(m_1 - m) \cdot l_1 \cdot O_1 + \exp(m_2 - m) \cdot l_2 \cdot O_2}{l}
$$

展开后即为：

$$
O = \frac{\exp(m_1 - m)}{l} \cdot l_1 \cdot O_1 + \frac{\exp(m_2 - m)}{l} \cdot l_2 \cdot O_2
$$

### 3.3 一般递推公式（核心）

将上述推导推广到 $T_c$ 个块的情形。设处理到第 $j$ 个 K/V 块后的状态为 $(m^{(j)}, l^{(j)}, u^{(j)})$，则递推关系为：

**Step 1 - 更新全局最大值：**

$$
m^{(j)} = \max\left(m^{(j-1)},\; \text{rowmax}(S_{ij})\right)
$$

其中 $S_{ij} = Q_i K_j^T / \sqrt{d}$，$\text{rowmax}$ 表示按行取最大值。

**Step 2 - 更新归一化因子：**

$$
l^{(j)} = \exp\left(m^{(j-1)} - m^{(j)}\right) \cdot l^{(j-1)} + \sum_k \exp\left(S_{ij}[k] - m^{(j)}\right)
$$

这里第一项将旧的归一化因子从旧最大值 $m^{(j-1)}$ 校正到新最大值 $m^{(j)}$，第二项加上当前块在新最大值下的贡献。

**Step 3 - 更新输出累加器：**

$$
u^{(j)} = \text{diag}\left(\exp\left(m^{(j-1)} - m^{(j)}\right)\right) \cdot u^{(j-1)} + \exp\left(S_{ij} - m^{(j)}\right) \cdot V_j
$$

这里 $u^{(j)}$ 存储的是**未归一化**的加权和。第一项将旧累加器的每一行乘以校正因子 $\exp(m^{(j-1)} - m^{(j)})$；第二项是当前块的贡献。

**最终输出：**

所有 $T_c$ 个块处理完毕后：

$$
O_i = \text{diag}\left(\frac{1}{l^{(T_c)}}\right) \cdot u^{(T_c)}
$$

### 3.4 正确性证明（简要）

我们通过归纳法证明，处理完前 $j$ 个块后，$u^{(j)}$ 满足：

$$
u^{(j)} = \sum_{t=1}^{j} \exp\left(S_{it} - m^{(j)}\right) \cdot V_t
$$

$$
l^{(j)} = \sum_{t=1}^{j} \text{rowsum}\left(\exp\left(S_{it} - m^{(j)}\right)\right)
$$

**基础情形** ($j = 1$)：

$$
m^{(1)} = \text{rowmax}(S_{i1}), \quad l^{(1)} = \text{rowsum}(\exp(S_{i1} - m^{(1)}))
$$

$$
u^{(1)} = \exp(S_{i1} - m^{(1)}) \cdot V_1
$$

显然成立。

**归纳步骤** ($j-1 \to j$)：

假设 $u^{(j-1)} = \sum_{t=1}^{j-1} \exp(S_{it} - m^{(j-1)}) \cdot V_t$，则：

$$
\text{diag}(\exp(m^{(j-1)} - m^{(j)})) \cdot u^{(j-1)} = \sum_{t=1}^{j-1} \exp(S_{it} - m^{(j)}) \cdot V_t
$$

加上当前块的贡献 $\exp(S_{ij} - m^{(j)}) \cdot V_j$ 后：

$$
u^{(j)} = \sum_{t=1}^{j} \exp(S_{it} - m^{(j)}) \cdot V_t
$$

归纳完成。最终 $O_i = u^{(T_c)} / l^{(T_c)}$ 即为标准 Attention 的精确结果。

### 3.5 Online Softmax 增量更新流程图

每一行单独更新。记旧最大值为 m，新最大值为 m′，历史校正因子为 α。

```mermaid
flowchart TD
    S["当前分数和旧 m"] --> M["取较大的 m′"]
    M --> A["α = exp(m − m′)"]
    M --> B["当前权重 P = exp(S − m′)"]
    A --> L["ℓ′ = αℓ + sum(P)"]
    A --> U["u′ = αu + PV"]
    B --> L
    B --> U
    L --> O["最后一块结束后 O = u′ / ℓ′"]
    U --> O
```

每加入一个 K/V 块，状态 $(m, l, O)$ 都要更新。指数校正因子 $\exp(m_{\text{old}} - m_{\text{new}})$ 把历史累积量换到新的最大值尺度，行末再归一化。

---

## 4. 完整算法伪代码

### 4.1 Flash Attention Forward Pass

这里采用 Q 为外层的稠密前向。每行至少有一个有效位置，省去 dropout 与边界处理。向量乘矩阵时，m、ℓ 和 α 沿列广播。

```text
for 每个 Q 行块:
    m, ℓ, u = −∞, 0, 0
    for 每个 KV 列块:
        S = Q @ K.T / sqrt(d)
        m_new = max(m, rowmax(S))
        α = exp(m - m_new)
        P = exp(S - m_new)
        ℓ = α * ℓ + rowsum(P)
        u = α * u + P @ V
        m = m_new
    O = u / ℓ
    写回 O，反向需要时一并保存 m + log(ℓ)
```

每轮都保存已归一化输出也是等价写法，但要在新块到来时先恢复它的相对权重。上面始终保存未归一化的 u，避免每轮除法。

### 4.2 关于 Dropout 和 Mask 的处理

缩放只应用一次。因果或窗口掩码会指定每行可见的列，完全被屏蔽的块不能直接计算 `exp(−∞ − (−∞))`。使用 dropout 时，概率分母仍按有效分数计算，乘 V 的权重要应用随机掩码与相应缩放。具体实现见[因果与局部遮蔽](/flashattention/06-advanced-features/01-causal-and-masking/)。

---

## 5. 内存复杂度分析

### 5.1 显式中间矩阵

只算单头前向额外存储，排除 Q、K、V 和 O。如果同时保留两张 FP16 的 N×N 矩阵 S 和 P，需要 `4N²` 字节。若复用同一块存储，只保留一张，容量就减半。

### 5.2 Flash Attention 的内存占用

片上只保留当前块和行状态。若训练时写出每行一个 FP32 的 LSE 供反向重建概率，其额外容量为 `4N` 字节。这里只比较这些对象，不包含其他临时区或随机数状态。

### 5.3 内存节省的量化分析

| N | 两张 FP16 矩阵 | 一张 FP16 矩阵 | 一列 FP32 LSE |
| --- | --- | --- | --- |
| 1024 | 4 MiB | 2 MiB | 4 KiB |
| 4096 | 64 MiB | 32 MiB | 16 KiB |
| 16384 | 1024 MiB | 512 MiB | 64 KiB |
| 65536 | 16 GiB | 8 GiB | 256 KiB |

### 5.4 内存使用对比图

N=16384 时，两张矩阵与一列 LSE 的容量比为 16384，一张矩阵与一列 LSE 的比为 8192。这个比值只针对表中对象。

{{< stateboard >}}
title: "长度 16384 的单头额外容量"
rows: ["对象", "存储量", "相比 LSE"]
steps:
  - title: "同时保存分数和概率"
    detail: "两张 FP16 矩阵各占 512 MiB。"
    cells: [["S 和 P"], ["1024 MiB"], ["16384 倍"]]
    focus: [[1, 0]]
  - title: "复用一个缓冲区"
    detail: "若两张矩阵的生存期不重叠，可使用同一缓冲区。"
    cells: [["S 或 P"], ["512 MiB"], ["8192 倍"]]
    focus: [[1, 0]]
  - title: "按行保留统计量"
    detail: "每行一个 FP32，合计 65536 字节。"
    cells: [["LSE"], ["64 KiB"], ["1 倍"]]
    focus: [[1, 0]]
{{< /stateboard >}}

---

## 6. IO 复杂度分析

IO 复杂度是 Flash Attention 的理论核心之一。在 memory-bound 的运算中，算法的实际运行速度主要取决于 HBM 访问次数，而非 FLOPs。

### 6.1 标准 Attention 的 IO 复杂度

标准 Attention 的 HBM 访问模式如下：

| 步骤 | 操作 | HBM 读取 | HBM 写入 |
|------|------|---------|---------|
| 1 | $S = QK^T$ | $O(Nd)$ 读 Q, K | $O(N^2)$ 写 S |
| 2 | $P = \text{softmax}(S)$ | $O(N^2)$ 读 S | $O(N^2)$ 写 P |
| 3 | $O = PV$ | $O(N^2) + O(Nd)$ 读 P, V | $O(Nd)$ 写 O |

**总 HBM 访问量**：$\Theta(Nd + N^2)$

当 $N \gg d$ 时（通常 $N = 1024 \sim 65536$，$d = 64 \sim 128$），主导项为 $\Theta(N^2)$。

### 6.2 分块后仍有重复读取

FA1 的定理 2 使用 $d \le M \le Nd$ 的两级存储模型，其中 $M$ 按标量个数计量。算法以 K/V 块为外层，列块宽度 $B_c=\Theta(M/d)$。K/V 总读取量为 $\Theta(Nd)$，每个列块还需要通读 Q 和当前行统计、部分输出；列块数约为 $N/B_c$。总计 $\Theta(Nd+Nd\lceil N/B_c\rceil)=\Theta(N^2d^2/M)$ 次 HBM 元素访问。[FA1 论文，定理 2](https://arxiv.org/abs/2205.14135)

### 6.3 额外存储与 IO 下界

当 $M=\Theta(Nd)$，片上容量与一整张序列乘头维矩阵同阶，上式才与仅读写输入、输出的 $\Theta(Nd)$ 同阶。现实中通常只能装下一个 tile：局部分数用完就可丢弃，仍需为其他 tile 再次搬运部分 Q/K/V。顺序不同的内核会重复读取不同的张量。

### 6.4 如何比较性能

当 $N \gg d$ 时，两种访问复杂度的主导项之比随 $M/d^2$ 变化。这是渐近比较；常数、缓存命中和实际 tile 均未计入，无法从这个比值换算出延迟倍数。[用 FP16 数字区分存储与传输](/flashattention/01-theory/02-io-awareness/)

## 7. Flash Attention v1 vs v2 的关键改进

### 7.1 循环顺序的调换

| 观察同一个前向任务 | FA1 论文算法 | FA2 前向 |
| --- | --- | --- |
| 固定的块 | 一对 K、V | 一组 Q 行 |
| 内层扫描 | 依次读取 Q 行块 | 依次读取 K、V 列块 |
| 每步更新 | 读回并更新部分输出 | 在片上更新 m、ℓ、u |
| 结束时 | 最后一次更新得到 O | 归一化得到 O，再写回 |

### 7.2 并行性的提升

v2 的循环顺序直接带来了更好的 GPU 并行性：

- **v1**：外层循环在 K/V 块上，内层的不同 Q 块需要共享同一个 K/V 块，限制了 Q 维度的并行
- **v2**：外层循环在 Q 块上，**每个 Q 块可以完全独立处理**，因此可以同时并行以下维度：
  - Batch 维度
  - Head 维度
  - Q 块维度

对于 GPU thread block 的分配，v2 的总并行单位为 $B \times h \times T_r$，远大于 v1 的 $B \times h$（其中 $B$ 为 batch size，$h$ 为 head 数）。

### 7.3 减少非矩阵乘法运算

**v1 的问题**：在累加 $O_i$ 时，每次都需要执行 rescaling：

$$
O_i \leftarrow \text{diag}\left(\frac{l_i}{l_{\text{new}}}\right) \cdot \exp(m_i - m_{\text{new}}) \cdot O_i + \text{diag}\left(\frac{1}{l_{\text{new}}}\right) \cdot \exp(m_{ij} - m_{\text{new}}) \cdot P_{ij} \cdot V_j
$$

其中 $\text{diag}(l_i / l_{\text{new}})$ 涉及逐元素除法等非矩阵乘法操作，这些操作在 Tensor Core 上效率极低。

在本文采用的 FA2 写法中，未归一化的累加量记作 $u_i$。

$$
u_i \leftarrow \exp(m_i - m_{\text{new}}) \cdot u_i + \exp(S_{ij} - m_{\text{new}}) \cdot V_j
$$

只在最终输出时做一次归一化 $O_i \leftarrow u_i / l_i$。这消除了内层循环中的 $\text{diag}(l_i / l_{\text{new}})$ 和 $\text{diag}(1/l_{\text{new}})$ 运算。

### 7.4 Warp 级别的工作划分

一个 warp 是一组 32 个线程。FA2 前向把不同的 Q 行分给不同 warp，它们共享 K 和 V，每组负责自己的输出行。这样可以减少把多个 warp 的部分结果写到共享内存再归并的工作。见 [FA2 论文第 3 节](https://arxiv.org/abs/2307.08691)。Hopper 上的搬运组和计算组属于[另一层实现](/flashattention/03-cuda-kernel/02-kernel-architecture-sm90/)。

### 7.5 性能对比总结

更多独立的 Q 块和更少的跨 warp 归并有助于提高利用率。实际差别取决于长度、头维和设备，参见[统一计时与工作量口径](/flashattention/07-usage-tutorial/04-benchmarking/)。

### 7.6 v1 与 v2 架构对比

{{< stateboard >}}
title: "两个 Q 块与两对 KV 的访问次序"
rows: ["循环", "FA1 固定 KV", "FA2 固定 Q"]
steps:
  - title: "第一轮"
    detail: "以 Q0、Q1 和 KV0、KV1 的稠密前向为例，FA2 这一列只跟一个负责 Q0 的任务。"
    cells: [["第一轮"], ["Q0 × KV0"], ["Q0 × KV0"]]
    focus: [[1, 0], [2, 0]]
  - title: "第二轮"
    detail: "FA1 继续消费 KV0。FA2 保留 Q0 的行状态，换入 KV1。"
    cells: [["第二轮"], ["Q1 × KV0"], ["Q0 × KV1"]]
    focus: [[1, 0], [2, 0]]
  - title: "写回"
    detail: "FA1 还需处理 KV1，FA2 的另一个独立任务处理 Q1。"
    cells: [["当前结果"], ["部分输出"], ["完整 O0"]]
    focus: [[1, 0], [2, 0]]
{{< /stateboard >}}

---

## 总结

每当最大值提高，旧的指数和与向量加权和都乘相同的校正因子。整个 Q 行块处理完毕才把两者相除。这样可以省去完整分数矩阵的存储，仍要支付跨块重复读入的成本。
---

## 导航

- 上一篇：[IO-Awareness 分析](/flashattention/01-theory/02-io-awareness/)
- 下一篇：[Online Softmax 深度解析](/flashattention/02-core-algorithm/01-online-softmax/)
- [返回目录](/flashattention/00-overview/overview/)
