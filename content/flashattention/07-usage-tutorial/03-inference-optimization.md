---
title: "推理优化"
description: "从预填充首次采样到追加解码，逐步验证 KV 页表、旋转位置与分段输出的合并。"
weight: 3
---

预填充先读完整提示词。用最后一个位置的输出就能采样第一个新 token。下一次模型调用才把这个新 token 对应的 K、V 加进缓存。看一次调用时，分清已经生成的 token 数和已经写入的 KV 长度。

## 目录

- [1. 概述](#1-概述)
- [2. KV Cache 基础](#2-kv-cache-基础)
- [3. flash_attn_with_kvcache 详解](#3-flash_attn_with_kvcache-详解)
- [4. Paged KV Cache](#4-paged-kv-cache)
- [5. 自回归生成实现](#5-自回归生成实现)
- [6. Flash Decoding（Split-KV）](#6-flash-decodingsplit-kv)
- [7. FP8 推理](#7-fp8-推理)
- [8. 性能优化策略](#8-性能优化策略)

---

## 1. 概述

推理阶段的注意力计算与训练有显著不同。自回归生成分为两个阶段：

```mermaid
flowchart TD
    P["预填充 · 写提示词的 KV"] --> S["用最后一个位置采样"]
    S --> D{"继续生成？"}
    D -->|"是"| Q["把新 token 作为输入"]
    Q --> W["按旧长度追加 K、V"]
    W --> R["读取新旧位置，完成本轮"]
    R --> L["调用方增加已缓存长度"]
    L --> S
    D -->|"否"| E["返回已生成的序列"]
```

| 阶段 | seqlen_q | seqlen_k | 特点 | 瓶颈 |
|------|----------|----------|------|------|
| Prefill | 长（数百~数千） | 等于 seqlen_q | 计算密集 | Compute Bound |
| Decode | 1 | 递增（cache 长度） | 带宽密集 | Memory Bound |

Flash Attention 针对两个阶段提供不同的优化策略。

---

## 2. KV Cache 基础

### 2.1 什么是 KV Cache

自回归模型每生成一个 token，需要与之前所有 token 计算注意力。KV Cache 将之前计算的 K、V 缓存在 GPU 内存中，避免重复计算：

```python
# 不使用 KV Cache：每步重新计算所有 K、V
# 步骤 1: Q=[t1], K=[t1], V=[t1]           → 1×1 注意力
# 步骤 2: Q=[t1,t2], K=[t1,t2], V=[t1,t2]  → 2×2 注意力
# 步骤 3: Q=[t1,t2,t3], K=[...], V=[...]   → 3×3 注意力
# 总计算: 1+4+9 = O(N³)

# 使用 KV Cache：只计算新 token，复用历史
# 步骤 1: Q=[t1], K=cache[t1], V=cache[t1]          → 1×1
# 步骤 2: Q=[t2], K=cache[t1,t2], V=cache[t1,t2]    → 1×2
# 步骤 3: Q=[t3], K=cache[t1,t2,t3], V=cache[...]   → 1×3
# 总计算: 1+2+3 = O(N²)
```

### 2.2 预分配 Cache

使用 MHA 模块时，可以预分配 KV Cache：

```python
from flash_attn.modules.mha import MHA

mha = MHA(
    embed_dim=1024,
    num_heads=16,
    num_heads_kv=4,        # GQA
    layer_idx=0,           # 必须指定 layer_idx
    causal=True,
    use_flash_attn=True,
)

# 预分配 KV Cache
kv_cache = mha.allocate_inference_cache(
    batch_size=32,
    max_seqlen=2048,
    dtype=torch.float16,
)
# kv_cache 形状: (batch_size, max_seqlen, 2, num_heads_kv, head_dim)
```

---

## 3. flash_attn_with_kvcache 详解

### 3.1 基本用法

`flash_attn_with_kvcache` 是推理的核心 API，支持 KV Cache 的原地更新和注意力计算：

```python
import torch
from flash_attn import flash_attn_with_kvcache

batch_size = 4
max_seqlen_k = 2048
num_heads = 32
num_heads_kv = 8
head_dim = 128

# 预分配 KV Cache
k_cache = torch.zeros(batch_size, max_seqlen_k, num_heads_kv, head_dim,
                      device='cuda', dtype=torch.float16)
v_cache = torch.zeros(batch_size, max_seqlen_k, num_heads_kv, head_dim,
                      device='cuda', dtype=torch.float16)

# 当前序列长度（每个 batch 元素的已缓存长度）
cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device='cuda')
```

### 3.2 Prefill 阶段

```python
# Prefill: 处理完整 prompt
prompt_len = 512
q = torch.randn(batch_size, prompt_len, num_heads, head_dim,
               device='cuda', dtype=torch.float16)
k = torch.randn(batch_size, prompt_len, num_heads_kv, head_dim,
               device='cuda', dtype=torch.float16)
v = torch.randn(batch_size, prompt_len, num_heads_kv, head_dim,
               device='cuda', dtype=torch.float16)

out = flash_attn_with_kvcache(
    q,
    k_cache, v_cache,
    k=k, v=v,               # 新的 K/V 会被写入 cache
    cache_seqlens=cache_seqlens,  # 告诉内核当前 cache 长度
    causal=True,
)
# cache_seqlens 不会自动更新，需要手动更新
cache_seqlens += prompt_len
```

### 3.3 Decode 阶段

```python
# Decode: 每次生成一个 token
q_new = torch.randn(batch_size, 1, num_heads, head_dim,
                    device='cuda', dtype=torch.float16)
k_new = torch.randn(batch_size, 1, num_heads_kv, head_dim,
                    device='cuda', dtype=torch.float16)
v_new = torch.randn(batch_size, 1, num_heads_kv, head_dim,
                    device='cuda', dtype=torch.float16)

out = flash_attn_with_kvcache(
    q_new,
    k_cache, v_cache,
    k=k_new, v=v_new,
    cache_seqlens=cache_seqlens,
    causal=True,
)
cache_seqlens += 1
```

### 3.4 融合 Rotary Embedding

旋转位置编码作用在 Q 和 K 上，缓存保存旋转后的 K 与未旋转的 V。不要在同一段历史中途才改用旋转。上一节没有旋转，这里从一个独立的空缓存开始。

见 [按位置 0 与 1 生成旋转表并验证 K、V](/flashattention/06-advanced-features/02-kv-cache-inference/)。其中先以 FP32 计算角度，再转换到输入的 dtype。`rotary_interleaved=False` 表示以前后半维配对。

### 3.5 获取 Softmax LSE

以下使用第 3.3 节已追加后的连续缓存，只查询，不重复追加同一个 token。

```python
out, softmax_lse = flash_attn_with_kvcache(
    q_new, k_cache, v_cache, cache_seqlens=cache_seqlens,
    return_softmax_lse=True, causal=True,
)
assert softmax_lse.shape == (batch_size, num_heads, 1)
```

---

## 4. Paged KV Cache

### 4.1 为什么需要 Paged KV Cache

连续 KV Cache 要求为每个序列预分配最大长度的内存。当 batch 中序列长度差异大时，造成大量浪费。Paged KV Cache（灵感来自操作系统的虚拟内存）将 Cache 分成固定大小的页，按需分配：

为了看清页内空槽，这里把页长缩小到四个 token。下节的 FA2 CUDA 接口使用实际支持的页长。

{{< stateboard >}}
title: "两条不等长序列怎样占用页池"
rows: ["物理页", "已用位置", "页内空槽", "归属"]
steps:
  - title: "A 填满首个物理页"
    detail: "A 的页表为 [P0]。P1 与 P2 尚未分配，不计入页内空槽。"
    cells: [["P0","P1","P2"], ["4","·","·"], ["0","·","·"], ["A 页 0","空闲","空闲"]]
    focus: [[1,0],[3,0]]
  - title: "B 写入两个 token"
    detail: "B 的页表为 [P1]。B0、B1 占掉两槽，剩下两槽仍属于 B。"
    cells: [["P0","P1","P2"], ["4","2","·"], ["0","2","·"], ["A 页 0","B 页 0","空闲"]]
    focus: [[1,1],[2,1],[3,1]]
  - title: "A 跨页追加"
    detail: "A 的页表扩成 [P0,P2]，B 仍为 [P1]。A4 写 P2 的首槽，P1 不动。"
    cells: [["P0","P1","P2"], ["4","2","1"], ["0","2","3"], ["A 页 0","B 页 0","A 页 1"]]
    focus: [[1,2],[3,2]]
{{< /stateboard >}}

### 4.2 初始化页表与追加 token

上图用三页表示 A 跨页，B 保持不动。以下另测页表能否把两条序列映射到交换后的物理页。页长改为 FA2 CUDA 支持的 256，页表改成 `[[1],[0]]`，两条请求各写一个位置。验证从 255 跨到 256 的代码见[完整跨页例子](/flashattention/06-advanced-features/02-kv-cache-inference/)。

```python
import torch
from flash_attn import flash_attn_with_kvcache

device = "cuda"
page_size, heads, dim = 256, 4, 64
k_cache = torch.zeros(2, page_size, heads, dim, device=device, dtype=torch.float16)
v_cache = torch.zeros_like(k_cache)
block_table = torch.tensor([[1], [0]], dtype=torch.int32, device=device)
lengths = torch.zeros(2, dtype=torch.int32, device=device)
q, k, v = [torch.randn(2, 1, heads, dim, device=device, dtype=k_cache.dtype) for _ in range(3)]
out = flash_attn_with_kvcache(
    q, k_cache, v_cache, k=k, v=v, cache_seqlens=lengths,
    block_table=block_table, causal=True,
)
lengths += k.size(1)
torch.testing.assert_close(k_cache[1, 0], k[0, 0])
torch.testing.assert_close(k_cache[0, 0], k[1, 0])
torch.testing.assert_close(out, v)
```

两条序列此时都只看得到各自的一个新 token，因此输出等于 V。继续生成前先判断将写入的位置是否已有物理页。FA2 此接口要求每页 token 数是 256 的倍数；接入服务框架还要核对页布局、dtype、KV 头数与设备，页表概念相同并不保证缓存可直接传递。[FA2 参数检查](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/csrc/flash_attn/flash_api.cpp)

## 5. 自回归生成实现

### 5.1 完整生成循环

用一个随机初始化的单层模型检查缓存位置。它有两颗注意力头、一个输出投影和一个残差加法。这里省去位置编码与前馈网络，只检查调用顺序和输出形状。运行需要 CUDA 与 FA2，生成的编号没有文本质量含义。

```python
import torch
from torch import nn
from flash_attn import flash_attn_with_kvcache

torch.manual_seed(0)
batch, heads, dim, vocab = 2, 2, 64, 32
width = heads * dim
opts = dict(device="cuda", dtype=torch.float16)
embed = nn.Embedding(vocab, width, **opts)
project = nn.Linear(width, 3 * width, **opts)
out_proj = nn.Linear(width, width, **opts)
lm_head = nn.Linear(width, vocab, **opts)

@torch.no_grad()
def generate(ids, steps):
    b, prompt = ids.shape
    kc = torch.zeros(b, prompt + steps, heads, dim, **opts)
    vc = torch.zeros_like(kc)
    lengths = torch.zeros(b, dtype=torch.int32, device=ids.device)
    outputs = []
    for _ in range(steps):
        hidden = embed(ids)
        n = ids.size(1)
        qkv = project(hidden).view(b, n, 3, heads, dim)
        q, k, v = (t.contiguous() for t in qkv.unbind(2))
        attn = flash_attn_with_kvcache(
            q, kc, vc, k=k, v=v, cache_seqlens=lengths, causal=True
        )
        hidden = hidden + out_proj(attn.reshape(b, n, width))
        lengths += n
        ids = lm_head(hidden[:, -1:]).argmax(dim=-1)
        outputs.append(ids)
    return torch.cat(outputs, dim=1), lengths

prompt = torch.randint(vocab, (batch, 512), device="cuda")
tokens, lengths = generate(prompt, 3)
assert tokens.shape == (batch, 3)
assert lengths.tolist() == [514, 514]
```

三轮分别写入 512、1、1 项。最后一次采样得到的 token 尚未作为输入，已缓存长度为 514。多层模型每层需要独立的 K、V 缓冲，所有层共同使用相同的旧长度，全部完成后再增加一次。

### 5.2 使用 cache_batch_idx

若只剩部分请求活跃，可以通过 `cache_batch_idx` 把紧凑输入映射回连续缓存的批次行。例如在第 3 节的四行连续缓存中，仅有编号 0、2 的请求继续生成。应将新的 Q、K、V 都裁成两行，传入相应映射，再只更新这两条请求的长度。有效索引不得超出缓存容量。详见 [FA2 签名与约束](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/flash_attn/flash_attn_interface.py)。

### 5.3 Left Padding 支持

```python
# 当 cache 的有效数据不从位置 0 开始时
cache_leftpad = torch.tensor([0, 100, 50, 0], dtype=torch.int32, device='cuda')

out = flash_attn_with_kvcache(
    q, k_cache, v_cache,
    cache_seqlens=cache_seqlens,
    cache_leftpad=cache_leftpad,  # 跳过每个序列开头的空白
    causal=True,
)
```

---

## 6. Flash Decoding（Split-KV）

### 6.1 原理

Decode 阶段（seqlen_q=1）的计算量小，单个 Thread Block 无法充分利用 GPU。Flash Decoding 将 KV 序列分成多个 split，每个 split 由独立的 Thread Block 并行处理，然后合并结果：

{{< stateboard >}}
title: "两个 split 的输出怎样合并"
rows: ["分段", "未归一化权重和", "局部输出", "合并系数", "加权贡献"]
steps:
  - title: "两个分段各自完成"
    detail: "为便于手算，两段已经换到同一分数尺度。"
    cells: [["A", "B"], ["1", "3"], ["2", "6"], ["·", "·"], ["·", "·"]]
    focus: [[1, 0], [1, 1], [2, 0], [2, 1]]
  - title: "算合并系数"
    detail: "将两个权重和分别除以总和 4。"
    cells: [["A", "B"], ["1", "3"], ["2", "6"], ["1/4", "3/4"], ["·", "·"]]
    focus: [[3, 0], [3, 1]]
  - title: "分别加权"
    detail: "局部输出保持 2 和 6。各自的加权贡献合计为 5。"
    cells: [["A", "B"], ["1", "3"], ["2", "6"], ["1/4", "3/4"], ["0.5", "4.5"]]
    focus: [[4, 0], [4, 1]]
{{< /stateboard >}}

最后结果为 **0.5 + 4.5 = 5**。直接平均会得到 4，丢掉两段的相对权重。实际内核可以通过每段 LSE 计算系数，参见[归并公式](/flashattention/06-advanced-features/02-kv-cache-inference/)。

### 6.2 使用方式

以下继续用第 3 节的连续缓存。不要让测试的每一轮都写入新数据，否则比较的有效长度会发生变化。

```python
def read_only(splits):
    return flash_attn_with_kvcache(
        q_new, k_cache, v_cache, cache_seqlens=cache_seqlens,
        num_splits=splits, causal=True,
    )

base = read_only(1)
for splits in (0, 4):
    torch.testing.assert_close(read_only(splits), base, atol=0.005, rtol=0.005)
```

### 6.3 FA2 怎样决定 split 数

`num_splits=0` 时，FA2 的 `num_splits_heuristic` 查看 batch、Q 头与行块构成的并行工作量，以及 K 的块数和可用 SM 数。工作量已经达到判定阈值时会选择 1；否则在有效候选中选达到最佳估计效率 85% 的最小 split 数，以减少额外读写。Hopper 的 `hopper/heuristics.h` 属于另一套实现，其启发式条件需要独立阅读。[FA2 分发与启发式](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/csrc/flash_attn/flash_api.cpp)

## 7. FP8 推理

### 7.1 基本用法

```python
from flash_attn_3.flash_attn_interface import flash_attn_func

# FP8 推理（仅限 H100/H200）
q_fp8 = q.to(torch.float8_e4m3fn)
k_fp8 = k.to(torch.float8_e4m3fn)
v_fp8 = v.to(torch.float8_e4m3fn)

# Per-head 缩放因子
q_descale = torch.ones(batch_size, num_heads_kv, device='cuda', dtype=torch.float32)
k_descale = torch.ones(batch_size, num_heads_kv, device='cuda', dtype=torch.float32)
v_descale = torch.ones(batch_size, num_heads_kv, device='cuda', dtype=torch.float32)

out = flash_attn_func(
    q_fp8, k_fp8, v_fp8,
    causal=True,
    q_descale=q_descale,
    k_descale=k_descale,
    v_descale=v_descale,
)
# out.dtype == torch.bfloat16（FP8 输出固定为 BF16）
```

### 7.2 FP8 KV Cache

FP8 KV Cache 可以将缓存大小减半，适合长序列推理：

```python
k_cache_fp8 = torch.zeros(batch_size, max_seqlen, num_heads_kv, head_dim,
                          device='cuda', dtype=torch.float8_e4m3fn)
v_cache_fp8 = torch.zeros(batch_size, max_seqlen, num_heads_kv, head_dim,
                          device='cuda', dtype=torch.float8_e4m3fn)
```

> 详见 [FP8 支持](/flashattention/06-advanced-features/04-fp8-support/)

---

## 8. 性能优化策略

### 8.1 Prefill vs Decode 优化

| 策略 | Prefill | Decode |
|------|---------|--------|
| Split-KV | 通常不需要 | 推荐 |
| PackGQA | 取决于序列长度 | 推荐 |
| FP8 | 可选（减少带宽） | 推荐（带宽瓶颈） |
| Paged KV | 可选 | 推荐（长序列） |

### 8.2 批量大小与 Split 平衡

先估算独立任务数，再量合并的代价。下面假设每个请求有 8 个可以独立调度的头组，每组只有一个 Q 行块，且列块足够多。

| 请求数 | 分段数 | 估算任务数 |
| --- | --- | --- |
| 1 | 1 | 8 |
| 1 | 16 | 128 |
| 32 | 1 | 256 |

这些数字只用于形成测试候选。头分组、调度策略与有效 KV 长度都会影响实际工作项数。最终比较必须计入归并时间。

### 8.3 内存带宽优化

1. GQA 可以减少独立的 KV 头数，PackGQA 影响查询分块利用率。两者的收益要分别测量。
2. 分页降低预留空间，但增加寻址工作。低精度存储还要检查设备接口与数值误差。
3. 融合位置编码时核对预填充与解码采用相同的旋转约定。

### 8.4 延迟优化清单

先用同一批有效长度做数值对照。随后预热相同形状，以设备事件记录完整调用。若使用 CUDA Graph，额外核对静态地址、长度张量更新和图重放输入，单列捕获时间。详见[计时步骤](/flashattention/07-usage-tutorial/04-benchmarking/)。

---

## 导航

- 上一篇：[训练集成](/flashattention/07-usage-tutorial/02-training-integration/)
- 下一篇：[性能测试](/flashattention/07-usage-tutorial/04-benchmarking/)
- [返回目录](/flashattention/00-overview/overview/)
