---
title: "因果遮蔽与 Masking"
description: "从两行五列推导因果边界，计算局部窗口的首尾位置，再区分块级跳过与逐项遮蔽。"
weight: 1
---

两个新查询要读取五个键，第一行能看到几个？FlashAttention 这里采用右下对齐。第一个查询对应键 3，可见键 0 到 3。第二个查询对应键 4，可以看全部五个。所有位置从 0 起编号。

## 目录

- [1. 概述](#1-概述)
- [2. 块级跳过优化](#2-块级跳过优化)
- [3. 元素级遮蔽](#3-元素级遮蔽)
- [4. 滑动窗口注意力](#4-滑动窗口注意力)
- [5. Softcap 机制](#5-softcap-机制)
- [6. 遮蔽与主循环的交互](#6-遮蔽与主循环的交互)
- [7. Attention Sink](#7-attention-sink)

---

## 1. 概述

| 规则 | 对哪一步生效 | 可观察的结果 |
| --- | --- | --- |
| 因果遮蔽 | 只保留不晚于查询位置的键 | 末行可以看到末列 |
| 滑动窗口 | 只保留对齐位置左右给定距离内的键 | 太远的过去也可能被排除 |
| 两者同时使用 | 取两组可见位置的交集 | 窗口右端不会越过查询 |
| softcap | 先压缩打分幅度 | 不改变可见位置集合 |

源码分两层。[block.h](https://github.com/Dao-AILab/flash-attention/blob/fa4-v4.0.0.beta39/hopper/block.h) 缩小待处理块的范围，[mask.h](https://github.com/Dao-AILab/flash-attention/blob/fa4-v4.0.0.beta39/hopper/mask.h) 处理边界块内的元素。

---

## 2. 块级跳过优化

### 2.1 基本原理

对于因果或局部注意力，大量的 K/V 块完全落在 mask 之外，无需加载和计算。`get_n_block_min_max()`（`hopper/block.h:14-59`）计算每个 Q 块需要处理的 KV 块范围 `[n_block_min, n_block_max)`：

以长度 6、每块 2 个位置为例。第 2、3 行需要 KV0 和 KV1，可跳过 KV2。下方分块图将逐格展开三类块。

因果遮蔽下，对角线以上的所有块完全被跳过，约节省 50% 的计算。

### 2.2 因果遮蔽的块边界计算

```cpp
// hopper/block.h:24-34
if constexpr (Is_causal || Is_local) {
    // 计算 Q 块的最大行索引
    int m_idx_max = (m_block + 1) * kBlockM;
    if (PackGQA) {
        m_idx_max = qhead_per_khead_divmod.divide(m_idx_max - 1) + 1;
    }
    // 对齐到 KV 序列坐标系
    int const n_idx = m_idx_max + seqlen_k - seqlen_q;
    int n_idx_right = !Is_local ? n_idx : n_idx + window_size_right;
    // 上界：超过此范围的 KV 块完全在 mask 外
    n_block_max = std::min(n_block_max, cute::ceil_div(n_idx_right, kBlockN));
}
```

**关键公式**：因果遮蔽要求 $j \le i + (S_k - S_q)$，其中 $i$ 是 Q 位置，$j$ 是 K 位置。对角线偏移 $(S_k - S_q)$ 确保因果 mask 对齐到右下角——这是 Flash Attention 的设计选择，支持 prefix-filling 场景。

### 2.3 局部注意力的双侧边界

```cpp
// hopper/block.h:36-45
if constexpr (Is_local) {
    int m_idx_min = m_block * kBlockM;
    if (PackGQA) { m_idx_min = qhead_per_khead_divmod.divide(m_idx_min); }
    int const n_idx = m_idx_min + seqlen_k - seqlen_q;
    int n_idx_left = n_idx - window_size_left;
    n_block_min = std::max(int(0), n_idx_left / kBlockN);
}
```

令 $c=i+S_k-S_q$，先把第 i 行换算到键的坐标。左右距离分别为 L 和 R 时，候选闭区间是 $[c-L,c+R]$，还要与 $[0,S_k-1]$ 相交。某侧为 −1 时，该侧不限制距离。开启因果遮蔽则另外要求 $j\le c$。见 [FA2 接口与不等长示例](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/README.md)。

### 2.4 因果遮蔽的块分类

前三帧看 6×6 等长输入，固定 Q 行 2、3。只有 j≤i 的位置可见。末帧换成 2×5，偏移改为 3。

{{< mechanism "fa-causal-tiles" >}}

---

## 3. 元素级遮蔽

### 3.1 Mask 结构体

`Mask`（`hopper/mask.h:17-42`）负责在选中的块内进行元素级遮蔽：

```cpp
template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma, bool SwapAB=false>
struct Mask {
    int const thread_idx;
    int const seqlen_q, seqlen_k;
    int const window_size_left, window_size_right, sink_token_length;
    cutlass::FastDivmod const attention_chunk_divmod;
    cutlass::FastDivmod const qhead_per_khead_divmod;
};
```

### 3.2 因果遮蔽的元素级实现

```cpp
// hopper/mask.h:88-102
if constexpr (Causal_mask) {
    for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
        int const row_idx = get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM;
        int const col_limit_right = row_idx + causal_row_offset;
        for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
            if (int(get<Col>(t0ScS_rowcol(_0{}, n))) >= col_limit_right) {
                tSrS_rowcol(m, n) = -INFINITY;  // 遮蔽为负无穷
            }
        }
    }
}
```

**算法**：对于 QK^T 矩阵中的每个元素 $(i, j)$，如果 $j \ge i + 1 + S_k - S_q - n\_block \cdot kBlockN$，则设为 $-\infty$。Softmax 后 $e^{-\infty} = 0$，该位置的贡献为零。

### 3.3 PackGQA 下的遮蔽

GQA 打包模式下，同一个 Tile 中包含多个 Q 头的数据。遮蔽需要从全局索引中反推实际的序列位置：

```cpp
// hopper/mask.h:79-86
if constexpr (PackGQA) {
    // idx = m_block * kBlockM + row → 分解为 (h_idx, m_idx)
    mma_m_idx = qhead_per_khead_divmod.divide(
        m_block * kBlockM + get<Row>(tScS_rowcol(...))
    );
    // 使用 __shfl_sync 广播到同组线程
}
```

---

## 4. 滑动窗口注意力

### 4.1 窗口参数

通过 `window_size=(left, right)` 参数配置：

| 参数值 | 含义 |
|--------|------|
| `(-1, -1)` | 全局注意力（无窗口限制） |
| `(-1, 0)` | 因果注意力（等价于 `causal=True`） |
| `(256, 0)` | 左侧至多 256 项，加上当前项，最多 257 项 |
| `(128, 128)` | 左右各至多 128 项，算上中心最多 257 项 |

### 4.2 双侧元素级遮蔽

```cpp
// hopper/mask.h:103-127
int const local_row_offset_right = causal_row_offset + window_size_right;
int const local_row_offset_left = causal_row_offset - 1 - window_size_left;

for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
    int const row_idx = get<Row>(...) + m_block * kBlockM;
    int col_limit_right = row_idx + local_row_offset_right;
    int col_limit_left = row_idx + local_row_offset_left;

    for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
        int const col_idx = get<Col>(t0ScS_rowcol(m, n));
        // 同时检查左右边界
        if (col_idx >= col_limit_right || col_idx < col_limit_left) {
            tSrS_rowcol(m, n) = -INFINITY;
        }
    }
}
```

### 4.3 滑动窗口的块级优化

假设 Q 和 K 等长，且至少有 513 个位置。查询 512、窗口 `(256, 0)` 时，有效闭区间为 [256,512]。每块 128 列，下表按这一行计数。

| 块编号 | K 的列范围 | 判断 | 可见列数 |
| --- | --- | --- | --- |
| 0 | 0–127 | 跳过 | 0 |
| 1 | 128–255 | 跳过 | 0 |
| 2 | 256–383 | 全可见 | 128 |
| 3 | 384–511 | 全可见 | 128 |
| 4 | 512–639 | 仅 512 可见 | 1 |

总计 257 项。若要包含当前位置在内共 256 项，应使用 `(255, 0)`。实际调度整个 Q 行块时，只有对所有行都无贡献的 KV 块才能跳过。

`n_block_min` 跳过窗口左侧之外的所有块，`n_block_max` 跳过窗口右侧之外的所有块。相比无优化的全序列扫描，滑动窗口的计算复杂度从 $O(N^2)$ 降至 $O(N \cdot W)$，其中 $W$ 是窗口大小。

---

## 5. Softcap 机制

### 5.1 作用

Softcap（分数截断）通过 `tanh` 限制 attention score 的幅度，防止极端分数主导 Softmax 输出。Gemma 2 等模型使用此技术：

$$S_{capped} = \text{softcap} \cdot \tanh\left(\frac{S}{\text{softcap}}\right)$$

### 5.2 实现

```cpp
// hopper/utils.h:635-641
template <typename Engine, typename Layout>
CUTLASS_DEVICE void apply_softcap(Tensor<Engine, Layout> &tensor, float const softcap) {
    #pragma unroll
    for (int i = 0; i < size(tensor); ++i) {
        tensor(i) = cutlass::fast_tanh(tensor(i) * softcap);
    }
}
```

注意：这里 `softcap` 参数实际传入的是 $1/\text{softcap}$（在 C++ 层预计算），乘以 score 后过 `tanh`，再在后续乘以 `softcap` 恢复尺度。

### 5.3 应用时序

先压缩原始分数，再执行遮蔽，最后做 softmax 和 PV。

`QKᵀ → 缩放与 softcap → mask → softmax → PV`

若先写入负无穷，再对整块做 tanh，屏蔽位置会变回有限数。把 mask 放在后面，可以让这些位置在存在有效键的行中取得零权重。

### 5.4 FP8 下的 Softcap

FP8 模式下，QK^T 的分数已经被 descale 因子缩放，Softcap 阈值需要相应调整：

```cpp
float softcap_val = params.softcap_val;
if constexpr (Has_softcap && Is_FP8) {
    softcap_val *= q_descale * k_descale;
}
```

---

## 6. 遮蔽与主循环的交互

### 6.1 迭代分离

主循环将 KV 块的遍历分为两个阶段，以减少不必要的 mask 检查：

```cpp
// hopper/block.h:103-118
// 阶段 1: 需要遮蔽的块（对角线附近）
int n_block_min_causal_local_mask = get_n_block_min_causal_local_mask(...);

// 阶段 2: 完全有效的块（对角线以下）
int n_block_min_before_local_mask = get_n_block_min_before_local_mask(...);
```

对第 4 节查询 512 的例子，起点为 `n_block_max − 1 = 4`。可见块的半开区间是 [2,5)，块 5 不在其中。

{{< stateboard >}}
title: "从右向左处理块 4、3、2"
rows: ["KV 块", "有效列数", "处理状态"]
steps:
  - title: "先看最右边界"
    detail: "块 4 中只有列 512 对查询 512 可见。"
    cells: [["0", "1", "2", "3", "4"], ["0", "0", "128", "128", "1"], ["跳过", "跳过", "待算", "待算", "遮蔽"]]
    focus: [[2, 4]]
  - title: "处理内部块"
    detail: "块 3 的 384 到 511 共 128 列全部有效。"
    cells: [["0", "1", "2", "3", "4"], ["0", "0", "128", "128", "1"], ["跳过", "跳过", "待算", "全算", "完成"]]
    focus: [[2, 3]]
  - title: "到达左端点"
    detail: "本例的左端点 256 恰好在块 2 开头。若改为 257，块 2 也要逐项遮蔽。"
    cells: [["0", "1", "2", "3", "4"], ["0", "0", "128", "128", "1"], ["跳过", "跳过", "全算", "完成", "完成"]]
    focus: [[2, 2]]
{{< /stateboard >}}

内部完全可见的块可以选择不执行边界掩码的计算路径。

### 6.2 Split-KV 与遮蔽的交互

Split-KV 模式下，每个 split 只处理 KV 块的一个子范围：

```cpp
// hopper/block.h:47-56
if constexpr (Split) {
    int num_n_blocks_per_split = ceil_div(n_block_max - n_block_min, num_splits_actual);
    n_block_min = n_block_min + split_idx * num_n_blocks_per_split;
    n_block_max = std::min(n_block_min + num_n_blocks_per_split, n_block_max);
}
```

因果遮蔽与 Split-KV 兼容——先计算因果边界，再在有效范围内分 split。

---

## 7. Attention Sink

### 7.1 概念

Attention Sink（注意力沉积）是指保留序列开头若干 token 的注意力连接，即使它们在滑动窗口之外。这在流式推理和长上下文场景中很重要。

### 7.2 实现

```cpp
// hopper/mask.h:113-120
// Sink token 区域始终保留
if (col_idx >= col_limit_right ||
    (col_idx < col_limit_left && col_idx >= col_limit_sink)) {
    tSrS_rowcol(m, n) = -INFINITY;
}
// col_limit_sink 之前的位置不会被遮蔽
```

`sink_token_length` 参数定义了保留的 token 数。当 `col_idx < col_limit_sink` 时，即使超出滑动窗口左边界，也不会被遮蔽。

`sink_token_length` 在所读版本中是 Hopper 内部 mask 结构的字段，FA2 的公开 `flash_attn_func` 没有这一参数。FA4 的 `learnable_sink` 则是参与归一化的每头 sink logit，与保留开头若干真实 token 的窗口语义不同。[Hopper mask](https://github.com/Dao-AILab/flash-attention/blob/fa4-v4.0.0.beta39/hopper/mask.h) · [FA4 接口](https://github.com/Dao-AILab/flash-attention/blob/fa4-v4.0.0.beta39/flash_attn/cute/interface.py)

### 7.3 使用场景

在等长输入的第 1000 行，若要保留开头 4 个真实位置，另保留最近 256 个位置（含当前项），左距离取 255。两段可见区域为 [0,3] 与 [745,1000]，中间 [4,744] 被遮蔽。若左距离改为 256，右侧一段变为 [744,1000]，共有 257 项。

---

## 导航

- 上一篇：[调试指南](/flashattention/05-code-walkthrough/03-debug-guide/)
- 下一篇：[KV Cache 与推理优化](/flashattention/06-advanced-features/02-kv-cache-inference/)
- [返回目录](/flashattention/00-overview/overview/)
