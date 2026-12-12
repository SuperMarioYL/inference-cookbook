---
title: "KV Cache 与推理优化"
description: "用一个跨页追加例子分清物理页、有效长度和写入方，再比较 2048 预分配与每页 256 的占用。"
weight: 2
---

缓存已经有 256 个 token，每页正好能装 256 个。现在追加一个，写在哪里？先算逻辑页，再查这条请求的页表。调用方要先给出足够的物理空间，内核才有地方写。

## 目录

- [1. 概述](#1-概述)
- [2. flash_attn_with_kvcache 工作流](#2-flash_attn_with_kvcache-工作流)
- [3. Paged KV Cache](#3-paged-kv-cache)
- [4. Flash Decoding（Split-KV）](#4-flash-decodingsplit-kv)
- [5. Combine Kernel](#5-combine-kernel)
- [6. 融合 Rotary Embedding](#6-融合-rotary-embedding)
- [7. 推理性能优化策略](#7-推理性能优化策略)

---

## 1. 概述

| 时机 | 调用方 | 注意力实现 |
| --- | --- | --- |
| 调用前 | 保证页表和缓存有效，传入旧长度 256 | 依据旧长度定位追加起点 |
| 计算时 | 传入新 Q、K、V | 写入新 K、V，使用共 257 个位置计算注意力 |
| 调用后 | 为下一次调用把长度记为 257 | 返回 O，缓存数据已原地更新 |

### 先确定本章两条源码路线

FA2 Python 示例来自 `flash_attn.flash_attn_interface`，对应 `csrc/flash_attn/flash_api.cpp` 中的 `mha_fwd_kvcache`。后文分析 `hopper/paged_kv.h`、`hopper/heuristics.h` 和 `hopper/flash_fwd_combine_kernel.h` 时转到 FA3 的页寻址、划分及合并实现。这些文件在同一个上游仓库中，各自有独立的调用入口。[FA2 Python](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/flash_attn/flash_attn_interface.py) · [FA3 内核](https://github.com/Dao-AILab/flash-attention/tree/fa4-v4.0.0.beta39/hopper)

## 2. flash_attn_with_kvcache 工作流

### 2.1 API 签名

```text
def flash_attn_with_kvcache(
    q,                   # (batch, seqlen_q, nheads, headdim)
    k_cache,             # (batch_cache, seqlen_cache, nheads_k, headdim) 或 Paged
    v_cache,             # 同 k_cache
    k=None,              # (batch, seqlen_new, nheads_k, headdim) 新 token
    v=None,              # 同 k
    rotary_cos=None,     # (seqlen_ro, rotary_dim/2) RoPE cos
    rotary_sin=None,     # RoPE sin
    cache_seqlens=None,  # (batch,) 或 int，当前缓存长度
    cache_batch_idx=None,# (batch,) 批次到 cache 的索引映射
    cache_leftpad=None,  # (batch,) 左侧 padding 偏移
    block_table=None,    # (batch, max_num_blocks) Paged KV 页表
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    rotary_interleaved=True,
    alibi_slopes=None,
    num_splits=0,        # 0=自动，>0=手动指定
    return_softmax_lse=False,
):
```

### 2.2 执行流程

{{< stateboard >}}
title: "追加一个 token，再用它计算注意力"
rows: ["时刻", "调用方记录", "物理页 3", "物理页 1"]
steps:
  - title: "准备第二页"
    detail: "页表 [3,1]。位置 0 到 255 在物理页 3，页 1 已预留。"
    cells: [["写入前"], ["256"], ["256 项"], ["0 项"]]
    focus: [[3, 0]]
  - title: "写入新向量"
    detail: "256 整除 256 得逻辑页 1，余数为 0，因此写物理页 1 的第 0 个位置。"
    cells: [["本次计算"], ["256"], ["256 项"], ["1 项"]]
    focus: [[3, 0]]
  - title: "记下下次起点"
    detail: "这次计算已经可以读取 257 项，调用方把下一次写入位置更新为 257。"
    cells: [["返回后"], ["257"], ["256 项"], ["1 项"]]
    focus: [[1, 0]]
{{< /stateboard >}}

### 2.3 原地 KV Cache 更新

同一次 API 调用中，新的 K、V 从旧长度开始追加，注意力可用新旧位置。不要提前增加 `cache_seqlens`，否则会越过原本应该写入的槽。实际启动几个设备内核还与是否拆分、合并等有关。[FA2 源码约定](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/flash_attn/flash_attn_interface.py)

---

## 3. Paged KV Cache

### 3.1 动机

比较三条等宽 KV 请求，长度分别为 500、100 和 1800。横向标尺相同，每条从左到右依次是已用、已分配但空闲、尚未分配给该请求的区域。

{{< mechanism "fa-kv-capacity" >}}

| 请求 | 有效位置 | 预留 2048 后剩余 | 页数 × 256 | 页末空槽 |
| --- | --- | --- | --- | --- |
| A | 500 | 1548 | 2 × 256 | 12 |
| B | 100 | 1948 | 1 × 256 | 156 |
| C | 1800 | 248 | 8 × 256 | 248 |
| 合计 | 2400 | 3744 | 11 页，共 2816 | 416 |

连续预留容量是 6144，空闲 3744。分页后分配容量降为 2816，剩余 416 个页内空槽。差额 3328 是这三条请求少占的槽位。已预分配的整个页池可能仍占用相同显存，腾出的页可由其他请求使用。

### 3.2 block_table 参数

回到开篇单条请求。FA2 CUDA 示例用两次调用模拟先填满第一页，再跨页写一个 token。为隔离寻址，Q、K、V 使用相同的头数和头维，不使用旋转。

```python
import torch
from flash_attn import flash_attn_with_kvcache

kc = torch.zeros(4, 256, 2, 64, dtype=torch.float16, device="cuda")
vc = torch.zeros_like(kc)
pages = torch.tensor([[3, 1]], dtype=torch.int32, device="cuda")
lengths = torch.zeros(1, dtype=torch.int32, device="cuda")
for n, page in [(256, 3), (1, 1)]:
    q, k, v = [torch.randn(1, n, 2, 64, device="cuda", dtype=kc.dtype) for _ in range(3)]
    out = flash_attn_with_kvcache(q, kc, vc, k=k, v=v, block_table=pages,
                                  cache_seqlens=lengths, causal=True)
    lengths += n
    torch.testing.assert_close(kc[page, :n], k[0])
    torch.testing.assert_close(vc[page, :n], v[0])
assert lengths.item() == 257
```

### 3.3 PagedKVManager

`PagedKVManager`（`hopper/paged_kv.h:17-92`）管理分页 KV Cache 的加载。核心挑战是从页表计算物理地址涉及 int64 除法运算，开销较大。

**优化策略**：线程组分工 + `__shfl_sync` 广播

```cpp
// hopper/paged_kv.h:133-153
void load_page_table(const int n_block) {
    for (int i = 0; i < kPageEntryPerThread; ++i) {
        int const row_idx = n_block * kBlockN + row;
        int page_idx, page_offset;
        // FastDivmod: 将 row_idx 分解为页号和页内偏移
        page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
        int const page = mPageTable[page_idx];  // 查页表
        tPrPageOffset[i] = {page, page_offset};
    }
}
```

**地址计算流程**：
1. 每个线程计算自己负责的若干行的页面地址
2. 使用 `cutlass::FastDivmod` 避免昂贵的整数除法
3. 通过 `__shfl_sync` 将计算结果广播给同 warp 的其他线程

先独立看一次寻址：同一逻辑序列的第 0 页和第 1 页可以落在页池里不相邻的位置。

{{< mechanism "fa-page-map" >}}

### 3.4 页面大小要求

FA2 稳定 CUDA 接口在 C++ 入口检查 `page_block_size % 256 == 0`。下面 Hopper 小节讲另一条实现路径，其 tile 选择不能反推为所有软件包的页大小。[FA2 检查](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/csrc/flash_attn/flash_api.cpp)

---

## 4. Flash Decoding（Split-KV）

### 4.1 问题

单 token 解码每个查询头只有一行，历史 KV 却可能很长。若可独立调度的行块很少，可以在列方向多分几段。代价是要额外保存各段输出并做一次合并。

### 4.2 Split-KV 方案

Flash Decoding 将 KV Cache 沿序列维度分成多个 split，每个 split 独立计算部分结果：

| 16 个有效位置 | 半开区间 | 交给合并阶段 |
| --- | --- | --- |
| 分段 0 | [0,4) | O₀ 和 LSE₀ |
| 分段 1 | [4,8) | O₁ 和 LSE₁ |
| 分段 2 | [8,12) | O₂ 和 LSE₂ |
| 分段 3 | [12,16) | O₃ 和 LSE₃ |

如果只有 15 项，最后一段处理 [12,15)，不能把未写入的槽当作第 16 项。

### 4.3 num_splits_heuristic

先用自动选择作为基准，再测 `num_splits=1`。同一输入应先比较输出，再比较包括合并在内的设备时间。具体启发式与实现版本有关，参见[分块策略](/flashattention/02-core-algorithm/02-tiling-strategy/)和 [Hopper heuristics.h](https://github.com/Dao-AILab/flash-attention/blob/fa4-v4.0.0.beta39/hopper/heuristics.h)。

---

## 5. Combine Kernel

### 5.1 作用

当 `num_splits > 1` 时，Flash Decoding 产生多组部分结果。Combine Kernel（`hopper/flash_fwd_combine_kernel.h`）使用 Online Softmax 技巧将它们合并为最终结果。

### 5.2 合并算法

每个 split $s$ 产生部分输出 $O_s$ 和部分 LSE（$L_s$）。合并步骤：

**步骤 1：计算全局 LSE**
$$L_{max} = \max_s L_s$$
$$L_{final} = \log\left(\sum_s e^{L_s - L_{max}}\right) + L_{max}$$

**步骤 2：计算权重**
$$w_s = \frac{e^{L_s - L_{max}}}{\sum_s e^{L_s - L_{max}}}$$

**步骤 3：加权合并输出**
$$O_{final} = \sum_s w_s \cdot O_s$$

```cpp
// hopper/flash_fwd_combine_kernel.h:345-381
// 数值稳定的 online-softmax 聚合
float lse_max = max_across_splits(ts2rrLSE);
float lse_sum = 0.f;
for (int s = 0; s < num_splits; ++s) {
    float scale = exp(ts2rrLSE(s) - lse_max);
    lse_sum += scale;
    ts2rrLSE(s) = scale;  // 复用存储权重
}
float inv_sum = 1.0f / lse_sum;
for (int s = 0; s < num_splits; ++s) {
    ts2rrLSE(s) *= inv_sum;  // 归一化权重
}
```

### 5.3 与 Online Softmax 的关系

这与 Flash Attention 主循环中的 Online Softmax 是同一数学原理——将全局 Softmax 分解为局部计算和后续修正。区别在于主循环在寄存器中修正，而 Split-KV 的修正需要通过一个独立的 Combine Kernel 完成，因为各 split 运行在不同的 thread block 上。

---

## 6. 融合 Rotary Embedding

### 6.1 融合动机

推理时 RoPE 需要对每个新 token 的 Q 和 K 施加旋转。如果独立执行，需要额外的 kernel launch 和内存读写。Flash Attention 将 RoPE 融合到 KV Cache 更新流程中：

| 输入 | 位置处理 | 是否写入缓存 |
| --- | --- | --- |
| Q | 按对应查询位置旋转 | 只用于本次注意力 |
| K | 按追加位置旋转 | 写入旋转后的 K |
| V | 不旋转 | 按原值写入 |

### 6.2 预先生成旋转表

以下 FA2 例子使用前后半维配对，分别在位置 0 和 1 写同一组向量，核对 K 随位置改变而 V 原样保存。先用 FP32 算角度，再转成输入精度。

```python
import torch
from flash_attn import flash_attn_with_kvcache

device, dtype = "cuda", torch.float16
dim, capacity = 64, 256
q, k, v = [torch.randn(1, 1, 2, dim, device=device, dtype=dtype) for _ in range(3)]
kc = torch.zeros(1, capacity, 2, dim, device=device, dtype=dtype)
vc = torch.zeros_like(kc)
lengths = torch.zeros(1, device=device, dtype=torch.int32)
positions = torch.arange(capacity, device=device, dtype=torch.float32)
inv_freq = 10000.0 ** (-torch.arange(0, dim, 2, device=device).float() / dim)
angles = torch.outer(positions, inv_freq)
cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)

for pos in (0, 1):
    out = flash_attn_with_kvcache(
        q, kc, vc, k=k, v=v, cache_seqlens=lengths,
        rotary_cos=cos, rotary_sin=sin, rotary_interleaved=False, causal=True,
    )
    lengths += 1
    x, y = k[:, 0].float().chunk(2, dim=-1)
    c, s = cos[pos].float(), sin[pos].float()
    expected = torch.cat((x*c - y*s, y*c + x*s), dim=-1)
    torch.testing.assert_close(kc[:, pos].float(), expected, rtol=.005, atol=.005)
    torch.testing.assert_close(vc[:, pos], v[:, 0])
```

### 6.3 位置索引

RoPE 的旋转角度取决于 token 在序列中的位置：
- **K**：在 `cache_seqlens` 位置开始旋转（新 token 紧接已缓存的 token）
- **Q**：因果模式下与 K 相同位置；全局注意力模式下所有 Q token 都使用 `cache_seqlens` 位置

---

## 7. 推理性能优化策略

### 7.1 Prefill vs Decode 选择

| 任务 | 候选入口 | 验证重点 |
| --- | --- | --- |
| 只算 prompt | flash_attn_func | 是否还需要保留 KV |
| 预填充并建缓存 | flash_attn_with_kvcache | 长度与预留位置 |
| 追加解码 | flash_attn_with_kvcache | 返回结果与下一次写入位置 |

### 7.2 Batch 大小与 Split 的平衡

增加 batch 或拆分数都可能提供更多并行任务，后者还增加归并开销。固定输入和设备，按[测速步骤](/flashattention/07-usage-tutorial/04-benchmarking/)比较。

### 7.3 Paged KV 的开销

比较相同有效长度下的延迟和可容纳请求数。分页需要查表，但减少预留的空槽。页池布局、设备和调度都会影响结果。

### 7.4 cache_batch_idx 的用途

当请求被动态调度（如连续 batching）时，逻辑 batch 索引可能与 KV Cache 中的物理位置不对应：

```python
# 3 个活跃请求，物理 cache 可容纳 8 个
# 请求 0 → cache 位置 2
# 请求 1 → cache 位置 5
# 请求 2 → cache 位置 0
cache_batch_idx = torch.tensor([2, 5, 0], dtype=torch.int32, device="cuda")
```

---

## 导航

- 上一篇：[因果遮蔽与 Masking](/flashattention/06-advanced-features/01-causal-and-masking/)
- 下一篇：[GQA 与 MQA](/flashattention/06-advanced-features/03-gqa-mqa/)
- [返回目录](/flashattention/00-overview/overview/)

内核接收到的块表来自推理引擎。两个请求能否指向同一块，以及请求结束后谁来减引用，可以接着看 [vLLM 的物理块池](/vllm/03-core-modules/03-block-pool/)。
