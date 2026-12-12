---
title: "基础用法"
description: "用 3、1、2 三条短序列核对累计偏移、变长注意力与恢复后的原始位置。"
weight: 1
---

## 目录

- [1. 安装与环境准备](#1-安装与环境准备)
- [2. 核心 API 概览](#2-核心-api-概览)
- [3. 基础 Self-Attention](#3-基础-self-attention)
- [4. 因果注意力](#4-因果注意力)
- [5. 滑动窗口注意力](#5-滑动窗口注意力)
- [6. GQA / MQA](#6-gqa--mqa)
- [7. 变长序列处理](#7-变长序列处理)
- [8. 常见问题与注意事项](#8-常见问题与注意事项)

---

## 1. 安装与环境准备

本篇示例使用 `from flash_attn import ...`，对应 FA2 稳定包 `flash-attn==2.8.3.post2`。先按[分代安装说明](/flashattention/00-overview/03-quick-start/)完成一次小规模数值验证，再增加头数或改变序列长度。

## 2. 核心 API 概览

先看三个量。Q、K、V 是否已合成一个张量？批内序列是否等长？是否需要把新 K、V 写入旧缓存？前两个决定输入布局，最后一个决定是否应使用缓存接口。

### 2.1 API 选择指南

| 场景 | 推荐 API | 理由 |
|------|---------|------|
| 标准自注意力 | `flash_attn_func` | 最通用 |
| QKV 已打包（如 BERT） | `flash_attn_qkvpacked_func` | 反向传播更快 |
| 交叉注意力 | `flash_attn_kvpacked_func` 或 `flash_attn_func` | KV 打包反向更快 |
| 动态 batch（不同长度） | `flash_attn_varlen_*` | 去除 padding，节省计算 |
| 推理解码 | `flash_attn_with_kvcache` | 内置 KV Cache 管理 |
| 完整 Transformer 层 | `MHA` 模块 | 集成投影、rotary 等 |

### 2.2 张量形状约定

Flash Attention 的所有函数遵循统一的张量形状约定：

```python
# 标准 API
q: (batch_size, seqlen_q, num_heads, head_dim)
k: (batch_size, seqlen_k, num_heads_k, head_dim)
v: (batch_size, seqlen_k, num_heads_k, head_dim)
out: (batch_size, seqlen_q, num_heads, head_dim)

# 打包 API
qkv: (batch_size, seqlen, 3, num_heads, head_dim)
kv:  (batch_size, seqlen, 2, num_heads_k, head_dim)

# 变长 API
q: (total_q, num_heads, head_dim)         # total_q = sum(seqlens_q)
k: (total_k, num_heads_k, head_dim)       # total_k = sum(seqlens_k)
cu_seqlens_q: (batch_size + 1,)           # int32, 累积序列长度
```

> **注意**：Flash Attention 使用 `(batch, seqlen, heads, headdim)` 布局，与 PyTorch 的 `nn.MultiheadAttention` 默认布局 `(seqlen, batch, embed_dim)` 不同。

---

## 3. 基础 Self-Attention

### 3.1 最简示例

```python
import torch
from flash_attn import flash_attn_func

# 参数
batch_size = 4
seqlen = 512
num_heads = 8
head_dim = 64

# 创建输入
q = torch.randn(batch_size, seqlen, num_heads, head_dim,
                device='cuda', dtype=torch.bfloat16)
k = torch.randn(batch_size, seqlen, num_heads, head_dim,
                device='cuda', dtype=torch.bfloat16)
v = torch.randn(batch_size, seqlen, num_heads, head_dim,
                device='cuda', dtype=torch.bfloat16)

# 前向传播
out = flash_attn_func(q, k, v)
# out.shape: (4, 512, 8, 64)
```

### 3.2 自定义 Softmax Scale

默认使用 $1/\sqrt{d}$，可以手动指定：

```python
out = flash_attn_func(q, k, v, softmax_scale=0.1)
```

### 3.3 QKV 打包输入

当 Q、K、V 来自同一个线性投影（如标准 Self-Attention），可以使用打包格式：

```python
from flash_attn import flash_attn_qkvpacked_func

# QKV 打包
qkv = torch.randn(batch_size, seqlen, 3, num_heads, head_dim,
                  device='cuda', dtype=torch.bfloat16)

out = flash_attn_qkvpacked_func(qkv)
```

打包格式在反向传播时更高效，因为梯度可以直接写入连续内存。

### 3.4 KV 打包输入（交叉注意力）

```python
from flash_attn import flash_attn_kvpacked_func

q = torch.randn(batch_size, seqlen_q, num_heads, head_dim,
               device='cuda', dtype=torch.bfloat16)
kv = torch.randn(batch_size, seqlen_k, 2, num_heads, head_dim,
                device='cuda', dtype=torch.bfloat16)

out = flash_attn_kvpacked_func(q, kv)
```

### 3.5 训练中的 Dropout

```python
# 训练模式
out = flash_attn_func(q, k, v, dropout_p=0.1)

# 推理模式（务必设为 0）
out = flash_attn_func(q, k, v, dropout_p=0.0)
```

---

## 4. 因果注意力

### 4.1 标准因果遮蔽

当 Q、K 等长时，第 i 个查询只能看到从 0 到 i 的键。不同长度的规则见下一节。

```python
out = flash_attn_func(q, k, v, causal=True)
```

### 4.2 因果对齐方式

Flash Attention 的因果遮蔽对齐到注意力矩阵的**右下角**。当 `seqlen_q != seqlen_k` 时：

```
seqlen_q=2, seqlen_k=5:
  K: [0] [1] [2] [3] [4]
Q:
[0]  1   1   1   1   0     ← Q[0] 看到 K[0..3]
[1]  1   1   1   1   1     ← Q[1] 看到所有 K
```

第一行可见 4 项，第二行可见 5 项。换一个长度组合，可以按[右下对齐图](/flashattention/06-advanced-features/01-causal-and-masking/)逐行核对。

### 4.3 等效的 window_size 写法

```python
# 以下两种写法等价
out1 = flash_attn_func(q, k, v, causal=True)
out2 = flash_attn_func(q, k, v, window_size=(-1, 0))
```

`window_size=(-1, 0)` 表示左侧无限制、右侧为 0（不看未来），这就是因果注意力。

---

## 5. 滑动窗口注意力

### 5.1 基本用法

滑动窗口限制注意力范围到附近的 token，降低长序列的计算复杂度：

```python
# 左边最多 256 项，加当前位置共 257 项
out = flash_attn_func(q, k, v, window_size=(256, 0))

# 双向 128 token 窗口
out = flash_attn_func(q, k, v, window_size=(128, 128))

# 全局注意力（默认）
out = flash_attn_func(q, k, v, window_size=(-1, -1))
```

### 5.2 window_size 参数说明

| 参数值 | 含义 | 适用场景 |
|--------|------|---------|
| `(-1, -1)` | 全局注意力 | 短序列、BERT |
| `(-1, 0)` | 因果注意力 | 标准 LLM |
| `(256, 0)` | 因果 + 滑动窗口 | Mistral、长序列 LLM |
| `(128, 128)` | 双向滑动窗口 | 音频、时序分析 |

### 5.3 Attention Sink

若要保留序列开头的若干真实位置，需先确认所用实现有对应接口。本篇 FA2 的 `flash_attn_func` 和 `flash_attn_with_kvcache` 都不接收 `sink_token_length`。Hopper 内部掩码与 FA4 的可学习 sink 也有不同语义，见[术语表](/flashattention/08-appendix/01-glossary/)。

---

## 6. GQA / MQA

### 6.1 分组查询注意力（GQA）

只需让 K/V 的头数少于 Q 的头数，Flash Attention 自动处理：

```python
num_heads_q = 32    # Q 头数
num_heads_kv = 8    # KV 头数（每 4 个 Q 头共享 1 个 KV 头）

q = torch.randn(batch_size, seqlen, num_heads_q, head_dim,
               device='cuda', dtype=torch.bfloat16)
k = torch.randn(batch_size, seqlen, num_heads_kv, head_dim,
               device='cuda', dtype=torch.bfloat16)
v = torch.randn(batch_size, seqlen, num_heads_kv, head_dim,
               device='cuda', dtype=torch.bfloat16)

# 自动检测并使用 GQA
out = flash_attn_func(q, k, v, causal=True)
```

**要求**：`num_heads_q` 必须是 `num_heads_kv` 的整数倍。

### 6.2 多查询注意力（MQA）

MQA 是 GQA 的特例，KV 只有 1 个头：

```python
q = torch.randn(batch_size, seqlen, 32, head_dim,
               device='cuda', dtype=torch.bfloat16)
k = torch.randn(batch_size, seqlen, 1, head_dim,    # 单 KV 头
               device='cuda', dtype=torch.bfloat16)
v = torch.randn(batch_size, seqlen, 1, head_dim,
               device='cuda', dtype=torch.bfloat16)

out = flash_attn_func(q, k, v, causal=True)
```

### 6.3 PackGQA 控制

以下单独演示 FA3 的 Hopper 入口。FA2 的稠密 `flash_attn_func` 自动处理 GQA 头数关系，签名中没有 `pack_gqa`。

```python
from flash_attn_3.flash_attn_interface import flash_attn_func

# 自动决策（默认）
out = flash_attn_func(q, k, v, causal=True)

# 手动启用（推理短序列时推荐）
out = flash_attn_func(q, k, v, causal=True, pack_gqa=True)
```

> 详见 [GQA 与 MQA 实现](/flashattention/06-advanced-features/03-gqa-mqa/)

---

## 7. 变长序列处理

### 7.1 为什么需要变长 API

稠密接口用 [B,S,H,d] 表示一批输入。长度不同时，变长接口用连续 token 行与前缀和描述各条序列。

例中三条序列长度为 3、1、2，累计偏移为 [0,3,4,6]。拼接后的第 3 行只属于中间那条序列。下标从 0 开始。

{{< mechanism "fa-unpad-pack" >}}

### 7.2 基础用法

```python
import torch
from flash_attn import flash_attn_varlen_func

lengths = [3, 1, 2]
cu = torch.tensor([0, 3, 4, 6], dtype=torch.int32, device="cuda")
q, k, v = [torch.randn(sum(lengths), 2, 64, device="cuda", dtype=torch.float16)
           for _ in range(3)]
out = flash_attn_varlen_func(q, k, v, cu, cu, max(lengths), max(lengths), causal=True)
assert out.shape == (6, 2, 64)
torch.testing.assert_close(out[3], v[3])
```

第二条序列只有一个位置，softmax 权重必为 1，因此可以直接用该行的 V 检查是否跨过了序列边界。

### 7.3 使用 unpad_input 工具

从原批次出发时，除了累计长度，还需要记录每一行在原张量中的位置，才能将结果放回对应槽。接着运行以下代码。

```python
from flash_attn.bert_padding import unpad_input, pad_input

valid = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0]], device="cuda", dtype=torch.bool)
x = torch.arange(9, device="cuda").reshape(3, 3, 1).float()
flat, idx, offsets, max_len, _ = unpad_input(x, valid)
assert offsets.tolist() == cu.tolist() and max_len == 3
assert flat.flatten().tolist() == [0, 1, 2, 3, 6, 7]
padded = pad_input(out, idx, 3, 3)
torch.testing.assert_close(padded[1, 0], out[3])
```

### 7.4 变长交叉注意力

Q 和 K/V 可以有不同的序列长度：

以下另取 Q 的三条长度为 1、1、2，K、V 保持上例的 3、1、2。最后一个累计偏移必须分别等于 Q 和 K 的实际行数。

```python
q_cross = torch.randn(4, 2, 64, device="cuda", dtype=k.dtype)
cu_q = torch.tensor([0, 1, 2, 4], dtype=torch.int32, device="cuda")
cross = flash_attn_varlen_func(q_cross, k, v, cu_q, cu, 2, 3)
assert cross.shape == q_cross.shape
```

---

## 8. 常见问题与注意事项

### 8.1 数据类型

Flash Attention 支持以下数据类型：

| 数据类型 | 前向 | 反向 | 备注 |
|---------|------|------|------|
| `torch.float16` | 支持 | 支持 | 通用 |
| `torch.bfloat16` | 支持 | 支持 | 推荐用于训练 |
| `torch.float8_e4m3fn` | 支持 | 不支持 | 仅推理，仅 SM90 |

### 8.2 Head Dimension 限制

- 支持的 Head Dimension：最大 256
- Flash Attention 内部会自动将 head_dim 向上对齐到 8 的倍数
- 常见的 head_dim 值：64, 80, 96, 128, 160, 192, 256

### 8.3 内存连续性

所有输入张量必须在最后一个维度上连续。如果遇到错误，使用 `.contiguous()`：

```python
q = q.contiguous()
k = k.contiguous()
v = v.contiguous()
```

### 8.4 确定性模式

```python
# 确定性反向传播（较慢但可复现）
out = flash_attn_func(q, k, v, deterministic=True)
```

### 8.5 Softcap

Gemma 2 等模型使用 Softcap 限制注意力分数：

```python
out = flash_attn_func(q, k, v, softcap=50.0)
```

Softcap 在 masking 之前应用：$S_{capped} = \text{softcap} \cdot \tanh(S / \text{softcap})$。

### 8.6 查看 FA2 的 dropout 测试输出

FA2 的测试接口会额外返回每行的 softmax log-sum-exp。要拿到包含 dropout 信息的 `S_dmask`，调用还需启用 dropout。

```python
out, softmax_lse, S_dmask = flash_attn_func(
    q, k, v, dropout_p=0.1, return_attn_probs=True
)
print(softmax_lse.shape, S_dmask.shape)
```

`S_dmask` 的符号编码保留或丢弃的位置，数值可能带有内核使用的缩放。需要逐元素核对归一化概率时，可以用一组小 Q、K 显式计算参考 softmax。[FA2 接口实现](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/flash_attn/flash_attn_interface.py)

---

## 导航

- 上一篇：[FP8 支持](/flashattention/06-advanced-features/04-fp8-support/)
- 下一篇：[训练集成](/flashattention/07-usage-tutorial/02-training-integration/)
- [返回目录](/flashattention/00-overview/overview/)
