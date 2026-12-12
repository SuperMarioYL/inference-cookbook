---
title: "Python API 参考"
description: "根据头数、打包轴、序列长度和缓存状态选择 FA2 接口，核对输入输出及原地更新。"
weight: 1
---

## 目录

- [1. 核心函数概览](#1-核心函数概览)
- [2. flash_attn_func — 标准 Attention](#2-flash_attn_func--标准-attention)
- [3. 打包变体 — QKVPacked 与 KVPacked](#3-打包变体--qkvpacked-与-kvpacked)
- [4. Varlen 变体 — 变长序列](#4-varlen-变体--变长序列)
- [5. flash_attn_with_kvcache — 推理专用](#5-flash_attn_with_kvcache--推理专用)
- [6. 后端选择逻辑](#6-后端选择逻辑)
- [7. 张量形状速查](#7-张量形状速查)

---

本页表列的函数属于 FA2 `v2.8.3.post2`。FA3 的同名函数额外支持 Hopper 路径的参数；FA4 beta39 的 `flash_attn_func` 是 `flash_attn.cute` 下的独立接口，返回 `(out, lse)`。将示例粘贴进模型前，先对上导入名、参数与返回值。[FA2 源码](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/flash_attn/flash_attn_interface.py) · [三代入口](/flashattention/00-overview/02-architecture-overview/)

## 1. 核心函数概览

Flash Attention 提供 7 个公开 API 函数：

| 函数 | 用途 | 训练/推理 |
|------|------|----------|
| `flash_attn_func` | 标准 Q/K/V 分离输入 | 训练 + 推理 |
| `flash_attn_qkvpacked_func` | QKV 打包输入 | 训练 + 推理 |
| `flash_attn_kvpacked_func` | Q 分离, KV 打包 | 训练 + 推理 |
| `flash_attn_varlen_func` | 变长序列（无 padding） | 训练 + 推理 |
| `flash_attn_varlen_qkvpacked_func` | 变长 + QKV 打包 | 训练 + 推理 |
| `flash_attn_varlen_kvpacked_func` | 变长 + KV 打包 | 训练 + 推理 |
| `flash_attn_with_kvcache` | KV Cache 推理 | 仅推理 |

假设 Q 有 4 个头，K、V 各有 2 个头。两个查询头共享同一个 KV 头。能否直接打包取决于哪几个张量要共用头维。

| 输入布局 | Q、K、V 的头维 | 本例能否直接使用 |
| --- | --- | --- |
| 三个张量 | 分别为 4、2、2 | 可以 |
| KV 打包 | Q 保持 4，KV 共用 2 | 可以 |
| QKV 打包 | 形状 [B,S,3,H,D] 只有一个 H | 不可以直接堆叠 |
| 变长版本 | 去掉填充，仍遵守对应的打包规则 | 按打包轴判断 |

下面固定同一批输入，B=1、S=3、每头宽度 D=64。K 和 V 可以沿新轴叠在一起。试着把 Q 也放到同一轴上，观察哪一列先不匹配。

{{< stateboard >}}
title: "打包轴与头数是两个不同的维度"
rows: ["轴", "Q", "K", "V"]
steps:
  - title: "先看三个张量"
    detail: "一条序列有三个位置。Q 的头数为 4，K 和 V 的头数均为 2。横线表示还没有打包轴。"
    cells: [["B", "S", "打包", "头数", "D"], ["1", "3", "–", "4", "64"], ["1", "3", "–", "2", "64"], ["1", "3", "–", "2", "64"]]
    focus: [[1, 3], [2, 3], [3, 3]]
  - title: "只打包 K 和 V"
    detail: "把 K 与 V 沿新轴叠起，轴内索引 0 对应 K，1 对应 V。合起来的形状为 [1,3,2,2,64]。两个 2 的含义不同。"
    cells: [["B", "S", "打包", "头数", "D"], ["1", "3", "–", "4", "64"], ["1", "3", "第 0 项", "2", "64"], ["1", "3", "第 1 项", "2", "64"]]
    focus: [[2, 2], [3, 2]]
  - title: "为什么不能直接放入 Q"
    detail: "将打包轴长度改成 3 仍要求三者共享同一头数。这里 4 和 2 不同，应保留单独的 Q。"
    cells: [["B", "S", "打包", "头数", "D"], ["1", "3", "待加入", "4", "64"], ["1", "3", "第 0 项", "2", "64"], ["1", "3", "第 1 项", "2", "64"]]
    focus: [[1, 3], [2, 3]]
{{< /stateboard >}}

只验证布局时可在 CPU 上运行这段代码，无需安装 FlashAttention。比较形状时别忘了用相同的序列长度。

```python
import torch

query = torch.empty(1, 3, 4, 64)
key = torch.empty(1, 3, 2, 64)
value = torch.empty_like(key)
kv = torch.stack((key, value), dim=2)
assert kv.shape == (1, 3, 2, 2, 64)
assert query.shape[2] != kv.shape[3]
assert query.shape[2] % kv.shape[3] == 0
```

Q 的头数须为 KV 头数的整数倍。若想理解共享后仍有多少个输出头，见 [GQA](/flashattention/06-advanced-features/03-gqa-mqa/)。

```python
# 导入
from flash_attn import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_kvpacked_func,
    flash_attn_varlen_func,
    flash_attn_varlen_qkvpacked_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_with_kvcache,
)
```

---

## 2. flash_attn_func — 标准 Attention

### 2.1 函数签名

接口签名节选，省略函数体。

```text
# flash_attn/flash_attn_interface.py
def flash_attn_func(
    q,                          # (batch_size, seqlen, nheads, headdim)
    k,                          # (batch_size, seqlen, nheads_k, headdim)
    v,                          # (batch_size, seqlen, nheads_k, headdim)
    dropout_p=0.0,              # Attention dropout 概率
    softmax_scale=None,         # 缩放因子，默认 1/sqrt(headdim)
    causal=False,               # 是否启用因果遮蔽
    window_size=(-1, -1),       # 滑动窗口 (left, right)，-1 表示无限
    softcap=0.0,                # 分数截断上限，0 表示不启用
    alibi_slopes=None,          # ALiBi 位置偏置斜率
    deterministic=False,        # 确定性反向传播（更慢但可复现）
    return_attn_probs=False,    # 返回 attention 概率（仅测试用）
):
```

### 2.2 参数详解

**输入张量**：

| 参数 | 形状 | 类型 | 说明 |
|------|------|------|------|
| `q` | `(B, S_q, H, D)` | FP16/BF16 | Query 张量 |
| `k` | `(B, S_k, H_k, D)` | FP16/BF16 | Key 张量 |
| `v` | `(B, S_k, H_k, D)` | FP16/BF16 | Value 张量 |

- `H_k` 可以小于 `H`，此时自动启用 GQA（`H` 必须能被 `H_k` 整除）
- `S_q` 和 `S_k` 可以不同（交叉注意力场景）
- 对齐要求需区分 Python 包装层和设备入口，部分前向路径会先补齐末维，返回前再裁掉。

**关键参数**：

| 参数 | 默认值 | 说明 |
|------|-------|------|
| `softmax_scale` | `None` → `D**(-0.5)` | Attention 分数缩放因子 |
| `causal` | `False` | Causal mask 对齐到矩阵右下角 |
| `window_size` | `(-1,-1)` | 左右距离，`(256,0)` 含当前位置最多 257 项 |
| `softcap` | `0.0` | 启用时 $S = \text{softcap} \cdot \tanh(S/\text{softcap})$ |
| `deterministic` | `False` | True 请求确定性反向实现，实际开销依输入而异 |

**ALiBi 支持**：

```python
import torch

# 每个头一个斜率，或者让两条序列分别持有一份
slopes = torch.tensor([0.5, 0.25, 0.125], dtype=torch.float32, device="cuda")
batched_slopes = slopes.repeat(2, 1)  # 形状 [2,3]
```

### 2.3 返回值

```python
out = flash_attn_func(q, k, v, causal=True)
# out: (batch_size, seqlen, nheads, headdim)

# 仅供测试。额外返回值不能当成公开的、准确归一化的概率矩阵。
out, softmax_lse, debug_mask = flash_attn_func(
    q, k, v, dropout_p=0.1, return_attn_probs=True
)
# softmax_lse 的逻辑维度为 batch、head、查询位置
```

### 2.4 使用示例

```python
import torch
from flash_attn import flash_attn_func

# 基础用法
B, S, H, D = 2, 1024, 32, 128
q = torch.randn(B, S, H, D, dtype=torch.float16, device="cuda")
k = torch.randn(B, S, H, D, dtype=torch.float16, device="cuda")
v = torch.randn(B, S, H, D, dtype=torch.float16, device="cuda")

out = flash_attn_func(q, k, v)  # (2, 1024, 32, 128)

# 因果 + GQA
H_kv = 8  # 4 个 query head 共享 1 个 KV head
k_gqa = torch.randn(B, S, H_kv, D, dtype=torch.float16, device="cuda")
v_gqa = torch.randn(B, S, H_kv, D, dtype=torch.float16, device="cuda")
out = flash_attn_func(q, k_gqa, v_gqa, causal=True)

# 滑动窗口 + Softcap
out = flash_attn_func(q, k, v, window_size=(256, 256), softcap=50.0)

# 训练时的 Dropout
out = flash_attn_func(q, k, v, dropout_p=0.1, causal=True)
```

---

## 3. 打包变体 — QKVPacked 与 KVPacked

### 3.1 flash_attn_qkvpacked_func

接口签名节选，省略函数体。

```text
# flash_attn/flash_attn_interface.py
def flash_attn_qkvpacked_func(
    qkv,                        # (batch_size, seqlen, 3, nheads, headdim)
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
```

**适用场景**：自注意力（Self-Attention），Q/K/V 来自同一输入的线性投影。

**性能优势**：反向传播时避免 `dQ`, `dK`, `dV` 的拼接操作（因为梯度直接写入 `dQKV` 张量的对应位置）。

```python
# 使用示例
qkv = torch.randn(B, S, 3, H, D, dtype=torch.float16, device="cuda")
out = flash_attn_qkvpacked_func(qkv, causal=True)
# out: (B, S, H, D)
```

### 3.2 flash_attn_kvpacked_func

接口签名节选，省略函数体。

```text
# flash_attn/flash_attn_interface.py
def flash_attn_kvpacked_func(
    q,                          # (batch_size, seqlen_q, nheads, headdim)
    kv,                         # (batch_size, seqlen_k, 2, nheads_k, headdim)
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
```

**适用场景**：交叉注意力（Cross-Attention），K 和 V 来自同一编码器输出。

---

## 4. Varlen 变体 — 变长序列

### 4.1 核心概念

Varlen（Variable Length）变体处理 **无 padding 的批量序列**。序列按照 batch 维度拼接成一个长张量，通过累计长度数组 `cu_seqlens` 标记每个序列的边界：

| 序列 | 原五个槽位 | 拼接后的半开区间 |
| --- | --- | --- |
| A | A0 A1 A2 PAD PAD | [0,3) |
| B | B0 B1 B2 B3 B4 | [3,8) |

拼接后得到 `A0 A1 A2 B0 B1 B2 B3 B4`，累计长度 `[0,3,8]`，最大长度 5。第一个位置总是从偏移 0 开始。

### 4.2 flash_attn_varlen_func

接口签名节选，省略函数体。

```text
# flash_attn/flash_attn_interface.py
def flash_attn_varlen_func(
    q,                          # (total_q, nheads, headdim)
    k,                          # (total_k, nheads_k, headdim)
    v,                          # (total_k, nheads_k, headdim)
    cu_seqlens_q,               # (batch_size + 1,) int32
    cu_seqlens_k,               # (batch_size + 1,) int32
    max_seqlen_q,               # int
    max_seqlen_k,               # int
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,           # 分页 KV Cache 页表
):
```

**关键参数**：

| 参数 | 说明 |
|------|------|
| `cu_seqlens_q` | 累计 Q 序列长度，如 `[0, 128, 384, 512]` 表示 3 个序列 |
| `cu_seqlens_k` | 累计 K 序列长度（可与 Q 不同） |
| `max_seqlen_q` | 最大 Q 序列长度（用于内核分块优化） |
| `max_seqlen_k` | 最大 K 序列长度 |
| `block_table` | 可选的分页 KV Cache 页表 |

```python
# 使用示例
total_q = 512
total_k = 512
cu_seqlens = torch.tensor([0, 128, 384, 512], dtype=torch.int32, device="cuda")
q = torch.randn(total_q, H, D, dtype=torch.float16, device="cuda")
k = torch.randn(total_k, H, D, dtype=torch.float16, device="cuda")
v = torch.randn(total_k, H, D, dtype=torch.float16, device="cuda")

out = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, 256, 256, causal=True)
# out: (512, H, D)
```

---

## 5. flash_attn_with_kvcache — 推理专用

### 5.1 函数签名

接口签名节选，省略函数体。

```text
# flash_attn/flash_attn_interface.py
def flash_attn_with_kvcache(
    q,                          # (batch_size, seqlen, nheads, headdim)
    k_cache,                    # (batch_size_cache, seqlen_cache, nheads_k, headdim)
    v_cache,                    # (batch_size_cache, seqlen_cache, nheads_k, headdim)
    k=None,                     # 新的 K 数据，追加到 cache
    v=None,                     # 新的 V 数据，追加到 cache
    rotary_cos=None,            # Rotary 余弦部分
    rotary_sin=None,            # Rotary 正弦部分
    cache_seqlens=None,         # 当前 cache 已有长度
    cache_batch_idx=None,       # Cache 行索引映射
    cache_leftpad=None,         # Cache 左填充偏移
    block_table=None,           # 分页 KV Cache 页表
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    rotary_interleaved=True,    # GPT-J 风格旋转
    alibi_slopes=None,
    num_splits=0,               # Flash Decoding 分块数
    return_softmax_lse=False,
):
```

### 5.2 核心特性

**In-place KV Cache 更新**：

```python
# 自动将 k, v 追加到 k_cache, v_cache
out = flash_attn_with_kvcache(
    q,                    # 新的 query token(s)
    k_cache, v_cache,     # 已有的 KV cache
    k=k_new, v=v_new,     # 新的 KV 数据
    cache_seqlens=cache_seqlens,  # 当前 cache 长度
    causal=True,
)
# 内核修改 K/V 数据。相同长度的批次还要由调用者更新长度。
cache_seqlens += k_new.size(1)
```

**分页 KV Cache（Paged Attention）**：

从空缓存开始，让两个独立请求分别使用物理页 1 和 0。调用前长度都为 0，调用后只有各自写入的一项可见。

```python
import torch
from flash_attn import flash_attn_with_kvcache

kc = torch.zeros(2, 256, 4, 64, device="cuda", dtype=torch.float16)
vc = torch.zeros_like(kc)
pages = torch.tensor([[1], [0]], device="cuda", dtype=torch.int32)
lengths = torch.zeros(2, device="cuda", dtype=torch.int32)
q, k, v = [torch.randn(2, 1, 4, 64, device="cuda", dtype=kc.dtype) for _ in range(3)]
out = flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=lengths,
                              block_table=pages, causal=True)
lengths += 1
torch.testing.assert_close(out, v)
torch.testing.assert_close(kc[1, 0], k[0, 0])
```

追加到下一页之前，先核对[跨页写入示例](/flashattention/06-advanced-features/02-kv-cache-inference/)。

**融合 Rotary Embedding**：

```python
# Rotary 在内核内部应用，避免额外的内存读写
out = flash_attn_with_kvcache(
    q, k_cache, v_cache,
    k=k_new, v=v_new,
    rotary_cos=cos, rotary_sin=sin,
    cache_seqlens=cache_seqlens,
    rotary_interleaved=True,   # GPT-J 风格
    causal=True,
)
```

### 5.3 Flash Decoding (num_splits)

```python
# 长序列推理时自动拆分 K/V 维度
out = flash_attn_with_kvcache(
    q, k_cache, v_cache,
    cache_seqlens=cache_seqlens,
    num_splits=0,  # 由当前实现的启发式选择
    causal=True,
)
```

`num_splits > 1` 时启用 Split-K 策略，将 K/V 序列拆分到多个 SM 上并行计算，通过 combine kernel 合并结果。这对长序列推理（seqlen_k >> seqlen_q）尤其有效。

---

## 6. 后端选择逻辑

### 6.1 CUDA vs Triton

```python
# flash_attn/flash_attn_interface.py
USE_TRITON_ROCM = os.getenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE") == "TRUE"
if USE_TRITON_ROCM:
    from .flash_attn_triton_amd import interface_fa as flash_attn_gpu
else:
    import flash_attn_2_cuda as flash_attn_gpu
```

- **NVIDIA GPU**：默认使用 CUDA 后端（`flash_attn_2_cuda`）
- **AMD GPU**：可通过环境变量启用 Triton 后端

### 6.2 SM80 vs SM90 选择

下方是 FA2 的辅助函数。设备 capability 和 dtype 等条件影响实现内部的块大小；换 GPU 不会把已导入的 FA2 函数变成 FA3 的 Hopper API。

```python
# flash_attn/flash_attn_interface.py
def _get_block_size_n(device, head_dim, is_dropout, is_causal):
    major, minor = torch.cuda.get_device_capability(device)
    is_sm80 = major == 8 and minor == 0   # A100
    is_sm8x = major == 8 and minor > 0    # A6000, L40
    is_sm90 = major == 9 and minor == 0   # H100
    # 根据架构选择不同的 block size
```

### 6.3 torch.compile 集成

Flash Attention 通过 `torch.library.custom_op` 注册自定义算子，支持 `torch.compile`：

以下为省略部分参数的伪代码。

```text
# flash_attn/flash_attn_interface.py
# PyTorch >= 2.4.0
@torch.library.custom_op("flash_attn::_flash_attn_forward", mutates_args=())
def _flash_attn_forward(q, k, v, ...):
    return flash_attn_gpu.fwd(q, k, v, ...)

@_flash_attn_forward.register_fake
def _flash_attn_forward_fake(q, k, v, ...):
    # 返回正确形状的空张量（符号推断）
    return torch.empty_like(q), torch.empty(...), ...
```

这允许 `torch.compile` 在不执行实际内核的情况下推断输出形状和类型。

---

## 7. 张量形状速查

### 7.1 标准函数

| 函数 | Q | K | V | Output |
|------|---|---|---|--------|
| `flash_attn_func` | `(B, S_q, H, D)` | `(B, S_k, H_k, D)` | `(B, S_k, H_k, D)` | `(B, S_q, H, D)` |
| `flash_attn_qkvpacked_func` | `(B, S, 3, H, D)` | — | — | `(B, S, H, D)` |
| `flash_attn_kvpacked_func` | `(B, S_q, H, D)` | `(B, S_k, 2, H_k, D)` | — | `(B, S_q, H, D)` |

### 7.2 Varlen 函数

| 函数 | Q | K | V | Output |
|------|---|---|---|--------|
| `flash_attn_varlen_func` | `(T_q, H, D)` | `(T_k, H_k, D)` | `(T_k, H_k, D)` | `(T_q, H, D)` |
| `flash_attn_varlen_qkvpacked_func` | `(T, 3, H, D)` | — | — | `(T, H, D)` |
| `flash_attn_varlen_kvpacked_func` | `(T_q, H, D)` | `(T_k, 2, H_k, D)` | — | `(T_q, H, D)` |

### 7.3 KV Cache 函数

| 参数 | 形状 | 说明 |
|------|------|------|
| q | `(B, S_q, H, D)` | 通常 `S_q = 1`（逐 token） |
| k_cache | `(B_c, S_c, H_k, D)` 或分页格式 | 已有 cache |
| v_cache | `(B_c, S_c, H_k, D)` 或分页格式 | 已有 cache |
| k (新) | `(B, S_q, H_k, D)` | 追加到 cache |
| v (新) | `(B, S_q, H_k, D)` | 追加到 cache |
| block_table | `(B, max_blocks)` | 分页页表 |

### 7.4 HeadDim 对齐

所有 API 要求 `headdim` 为 8 的倍数。不满足时自动 padding：

```python
# flash_attn/flash_attn_interface.py
head_size_og = q.size(3)
if head_size_og % 8 != 0:
    q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
    k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
    v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
# 输出时 unpad: out = out[..., :head_size_og]
```

---

## 导航

- 上一篇：[SM80 内核实现对比](/flashattention/03-cuda-kernel/05-kernel-sm80/)
- 下一篇：[Autograd 集成](/flashattention/04-python-api/02-autograd-integration/)
- [返回目录](/flashattention/00-overview/overview/)
