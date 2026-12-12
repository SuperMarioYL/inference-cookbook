---
title: "注意力机制深度解析"
description: "通过一行手算、两种因果边界与可运行的多头注意力，理解历史位置如何影响新的查询。"
weight: 2
---

手册的第三个位置能读到前两个位置以及自己。它先用查询 Q 与三个键 K 打分，用 softmax 将分数转为权重，再把三个值 V 按权重相加。先算一个输出分量，就能知道新上文在哪里影响了结果。

## 手算第三个位置

{{< stateboard >}}
title: "把三个分数变成一个输出"
rows: ["位置", "缩放后", "指数", "权重", "V", "贡献"]
steps:
  - title: "按列打分"
    detail: "三个键来自三个不同位置，缩放后的分数给定为 0、0、ln 2。这里仅看 V 的一个分量。"
    cells: [["1", "2", "3"], ["0", "0", "ln 2"], ["·", "·", "·"], ["·", "·", "·"], ["2", "4", "6"], ["·", "·", "·"]]
    focus: [[1, 2]]
  - title: "沿行归一化"
    detail: "三个分数的指数为 1、1、2，除以总和 4。权重和为 1。"
    cells: [["1", "2", "3"], ["0", "0", "ln 2"], ["1", "1", "2"], ["¼", "¼", "½"], ["2", "4", "6"], ["·", "·", "·"]]
    focus: [[3, 0], [3, 1], [3, 2]]
  - title: "得到 4.5"
    detail: "逐列计算权重与 V 的乘积，再沿行相加。0.5 + 1 + 3 = 4.5。"
    cells: [["1", "2", "3"], ["0", "0", "ln 2"], ["1", "1", "2"], ["¼", "¼", "½"], ["2", "4", "6"], ["0.5", "1", "3"]]
    focus: [[5, 0], [5, 1], [5, 2]]
{{< /stateboard >}}

对一个头，若查询有 m 行、键有 n 行，每个键的维度为 d，则 $QK^\top$ 的形状是 m×n。用 $\sqrt{d}$ 缩放点积可以控制分数幅度。加上表示可见性的偏置 M 后，每行独立归一化。

$$
P = \operatorname{softmax}\left(QK^\top/\sqrt{d} + M\right),\qquad O = PV .
$$

## 两种容易混淆的跨段关系

| 场景 | Q 从哪里来 | K、V 从哪里来 |
|---|---|---|
| 普通因果自注意力 | 当前序列的一个位置 | 同一序列的可见位置 |
| 编码器与解码器之间的交叉注意力 | 解码器 | 另一条输入经过编码器后的输出 |
| CacheBlend 论文讨论的跨文档注意力 | 手册 M 中的一个位置 | 同一提示中可见的 R 与 M |

最后一行依然在运行因果自注意力。把 R 放到 M 的前面，会为后者增加可见的列。

{{< stateboard >}}
title: "把检索结果放到手册之前"
rows: ["输入", "M 的上文"]
steps:
  - title: "单独处理手册"
    detail: "单独编码 M 时，M2 可以看到 M1。"
    cells:
      - ["M1", "M2", "·", "·"]
      - ["M1", "·", "·", "·"]
    focus: [[0, 0], [0, 1]]
  - title: "拼入检索结果"
    detail: "检索段落 R 在前面，两段文字现在属于同一条因果序列。"
    cells:
      - ["R1", "R2", "M1", "M2"]
      - ["R1", "R2", "M1", "·"]
    focus: [[0, 0], [0, 1], [0, 3]]
  - title: "比较同一个 M2"
    detail: "对 M2 而言，前面新增了 R1 与 R2。这正是旧隐藏状态缺少的信息。"
    cells:
      - ["R1", "R2", "M1", "M2"]
      - ["R1", "R2", "M1", "·"]
    focus: [[1, 0], [1, 1]]
{{< /stateboard >}}

## 先决定可见列，再归一化

序列 A、B、C、D 中，查询 C 可以读 A、B、C。若四个分数本来都是 0，因果掩码会在 softmax 之前把 D 排除。下表中的 0 有两种含义，先看所在行。

| 查询 C | A | B | C | D |
|---|---:|---:|---:|---:|
| 原分数 | 0 | 0 | 0 | 0 |
| 加性偏置 | 0 | 0 | 0 | −∞ |
| 指数 | 1 | 1 | 1 | 0 |
| 最终权重 | 1/3 | 1/3 | 1/3 | 0 |

作者原型在检查层压紧查询，用 [xFormers 的右下对齐掩码](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L210-L222)。2 行 Q 与 4 列 K 的第一行读到哪一列，取决于矩形尺寸。把查询原位置从 2、3 换成 1、3，观察第三帧。

{{< mechanism "cacheblend-causal-corner" >}}

这个掩码没有接收逐行的原 token 下标。若需要严格按原位置构造因果边界，可以用下面的 CPU 例子对照原位置和右对齐的区别。

```python
import torch

keys = torch.arange(4)
positions = torch.tensor([1, 3])
original = keys[None, :] <= positions[:, None]
aligned = keys[None, :] <= (torch.arange(2) + 4 - 2)[:, None]
assert original.sum(1).tolist() == [2, 4]
assert aligned.sum(1).tolist() == [3, 4]
assert (aligned & ~original).nonzero().tolist() == [[0, 2]]
```

## 少算几行，能省什么

只看注意力的两次矩阵乘法，若 Q、K、V 的每头维度都是 d，密集打分和加权的工作量都与 m×n×d 同阶。把 Q 从 4 行压到 2 行，可以少算一半的分数位置，仍有 4 列 KV。若读取或选择候选花费较大，[端到端时间](../03-system-design/04-pipeline-optimization.md)不会按行数等比例下降。

权重是否集中也不足以决定哪些文档位置该重算。例如五个权重为 0.01、0.02、0.85、0.10、0.02，第三项占 85%。若第三项的新旧 V 恰好相同，它的 V 差值分数为 0。比较[高偏差位置](../02-theory/02-mathematical-foundations.md)时必须另取一份参考。

## 在 CPU 上验证整段和逐步计算

下面是单层 PyTorch 参考实现。这里传给 `masked_fill` 的布尔值 True 表示遮蔽，与上一例表示可见的布尔值相反。示例不加位置编码，追加缓存使用拼接，便于检查每一行。

```python
import torch
import torch.nn.functional as F
import math

class ScaledDotProductAttention(torch.nn.Module):
    """Scaled Dot-Product Attention 完整实现"""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None, return_weights=False):
        """
        Args:
            query: [batch, num_heads, seq_len_q, head_dim]
            key:   [batch, num_heads, seq_len_k, head_dim]
            value: [batch, num_heads, seq_len_k, head_dim]
            mask:  [batch, 1, seq_len_q, seq_len_k] or broadcastable

        Returns:
            output: [batch, num_heads, seq_len_q, head_dim]
            attn_weights (optional): [batch, num_heads, seq_len_q, seq_len_k]
        """
        d_k = query.shape[-1]

        # Step 1: 计算注意力分数
        # [batch, heads, seq_q, head_dim] @ [batch, heads, head_dim, seq_k]
        # -> [batch, heads, seq_q, seq_k]
        scores = torch.matmul(query, key.transpose(-2, -1))

        # Step 2: 缩放
        scores = scores / math.sqrt(d_k)

        # Step 3: 应用掩码（如果有）
        if mask is not None:
            # mask 中 True 的位置会被设为 -inf
            scores = scores.masked_fill(mask, float('-inf'))

        # Step 4: Softmax 归一化
        attn_weights = F.softmax(scores, dim=-1)

        # Step 5: Dropout（训练时）
        attn_weights = self.dropout(attn_weights)

        # Step 6: 加权求和
        # [batch, heads, seq_q, seq_k] @ [batch, heads, seq_k, head_dim]
        # -> [batch, heads, seq_q, head_dim]
        output = torch.matmul(attn_weights, value)

        if return_weights:
            return output, attn_weights
        return output


class MultiHeadSelfAttention(torch.nn.Module):
    """多头自注意力完整实现"""

    def __init__(self, hidden_size, num_heads, dropout=0.0):
        super().__init__()
        assert hidden_size % num_heads == 0

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        # 投影层
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

        self.attention = ScaledDotProductAttention(dropout)

    def forward(self, hidden_states, attention_mask=None, use_cache=False, past_kv=None):
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size]
            attention_mask: 可广播至 [batch, heads, seq_len, past_len + seq_len]
            use_cache: 是否返回 KV Cache
            past_kv: (past_key, past_value) 之前缓存的 KV

        Returns:
            output: [batch, seq_len, hidden_size]
            present_kv (optional): (key, value) 当前的 KV
        """
        batch_size, seq_len, _ = hidden_states.shape

        # 投影
        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)

        # 重塑为多头形式
        query = self._reshape_for_multihead(query, batch_size)
        key = self._reshape_for_multihead(key, batch_size)
        value = self._reshape_for_multihead(value, batch_size)

        # 如果有过去的 KV，拼接
        if past_kv is not None:
            past_key, past_value = past_kv
            key = torch.cat([past_key, key], dim=2)
            value = torch.cat([past_value, value], dim=2)

        # 计算注意力
        attn_output = self.attention(query, key, value, mask=attention_mask)

        # 重塑回原始形状
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)

        # 输出投影
        output = self.o_proj(attn_output)

        if use_cache:
            return output, (key, value)
        return output

    def _reshape_for_multihead(self, x, batch_size):
        """[batch, seq, hidden] -> [batch, heads, seq, head_dim]"""
        x = x.view(batch_size, -1, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

torch.manual_seed(7)
attn = MultiHeadSelfAttention(hidden_size=8, num_heads=2).eval()
x = torch.randn(1, 4, 8)
blocked = torch.ones(4, 4, dtype=torch.bool).triu(1)
with torch.no_grad():
    whole = attn(x, attention_mask=blocked)
    first, kv = attn(x[:, :3], attention_mask=blocked[:3, :3], use_cache=True)
    last, full_kv = attn(x[:, 3:], past_kv=kv, use_cache=True)
torch.testing.assert_close(first, whole[:, :3])
torch.testing.assert_close(last, whole[:, 3:])
assert full_kv[0].shape == (1, 2, 4, 4)
```

最后一次调用只有一个最新位置，所有键都可见。若一次追加多个位置，仍要遮住新片段中相对当前查询位于未来的列。下一篇跟着[生成的第一个 token](./03-llm-inference.md)看模型何时留下这些 KV。
