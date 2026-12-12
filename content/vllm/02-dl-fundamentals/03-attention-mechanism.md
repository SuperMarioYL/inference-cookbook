---
title: "注意力机制原理"
weight: 3
description: "用三组四维向量手算一次注意力，再给四个位置加因果掩码，检查归一化结果和每头缓存量。"
---

在“张三今天去了公园，他……”里，读到“他”时，人可以回头找“张三”。模型也能把此前位置的内容组合进当前表示。这个例子说明回看历史的用途。某一层是否真的把最高权重分给“张三”，要从该层的计算结果判断。

## 一行查询如何得到一个向量

把每个输入位置投影成三份向量。查询 Q 描述当前要找什么，键 K 用来比较相关程度，值 V 是最终要取出的内容。先只看一个头，也暂时允许每个位置看全部输入。

对一个查询，逐个与键做点积，除以键维度的平方根，再沿键这一维做 softmax。softmax 把分数变成总和为 1 的非负权重。最后用这些权重加权求和 V 的各行。

$$
A = \operatorname{softmax}(QK^\top / \sqrt{d_k}),\qquad O=AV
$$

```python
import torch
import torch.nn.functional as F

d_k = 4

Q = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],  # token 0 的 query
    [0.0, 1.0, 0.0, 1.0],  # token 1 的 query
    [1.0, 1.0, 0.0, 0.0],  # token 2 的 query
])

K = torch.tensor([
    [1.0, 0.0, 0.0, 1.0],  # token 0 的 key
    [0.0, 1.0, 1.0, 0.0],  # token 1 的 key
    [1.0, 1.0, 1.0, 1.0],  # token 2 的 key
])

V = torch.tensor([
    [1.0, 2.0, 3.0, 4.0],  # token 0 的 value
    [5.0, 6.0, 7.0, 8.0],  # token 1 的 value
    [9.0, 10., 11., 12.],  # token 2 的 value
])
scores = Q @ K.T
assert scores.tolist() == [[1, 1, 2]] * 3
weights = F.softmax(scores / d_k**0.5, dim=-1)
output = weights @ V
print(weights)
print(output[0])
```

第一行 Q 是 [1, 0, 1, 0]，所以点积只需把每个键的第 1、3 个分量相加。三个查询虽有区别，却恰好得到相同的三项分数。

{{< stateboard >}}
title: "第一行查询如何分配权重"
rows: ["键的位置", "点积", "除以 2", "权重"]
steps:
  - title: "三个键"
    detail: "Q 的四个分量与每个键逐项相乘再相加，第三个键得分最高。"
    cells: [["K0", "K1", "K2"], ["1", "1", "2"], ["·", "·", "·"], ["·", "·", "·"]]
    focus: [[1, 0], [1, 1], [1, 2]]
  - title: "缩放"
    detail: "键有四维，除以 √4 后分数差从 1 缩小到 0.5。"
    cells: [["K0", "K1", "K2"], ["1", "1", "2"], ["0.5", "0.5", "1"], ["·", "·", "·"]]
    focus: [[2, 0], [2, 1], [2, 2]]
  - title: "归一化"
    detail: "对三个值取指数再除以总和。V2 贡献最大，V0 与 V1 权重相同。"
    cells: [["K0", "K1", "K2"], ["1", "1", "2"], ["0.5", "0.5", "1"], ["0.2741", "0.2741", "0.4519"]]
    focus: [[3, 0], [3, 1], [3, 2]]
{{< /stateboard >}}

| 查询 | K0 | K1 | K2 |
|---|---:|---:|---:|
| Q0 | 0.2741 | 0.2741 | 0.4519 |
| Q1 | 0.2741 | 0.2741 | 0.4519 |
| Q2 | 0.2741 | 0.2741 | 0.4519 |

输出第一维约为 `0.2741 × 1 + 0.2741 × 5 + 0.4519 × 9 ≈ 5.71`。程序用未舍入的权重计算。若不缩放，第三项权重约为 0.5761。向量维度增大时，若各分量近似独立且方差为 1，点积的标准差随 √d 增长。缩放有助于避免 softmax 过早集中在个别位置。

## 生成模型能读哪些位置

预测下一个 token 时，查询 i 可以读取 0 到 i，包括自身。未来位置的分数在归一化前设为负无穷，指数便为零。位置从 0 开始计。

{{< mechanism "vllm-causal-mask" >}}

换成下面一组已经缩放的四行分数。读图时停在 Q2，最后一格不可读。代码中即使把那一格从 9 改成 900，整行权重也不变。

```python
import torch

scores = torch.tensor([[0.5, 9, 9, 9],
                       [0.3, 0.7, 9, 9],
                       [0.2, 0.4, 0.6, 9],
                       [0.1, 0.3, 0.5, 0.8]])
visible = torch.ones_like(scores, dtype=torch.bool).tril()
weights = scores.masked_fill(~visible, -torch.inf).softmax(dim=-1)
assert torch.allclose(weights.sum(-1), torch.ones(4))
assert (weights[~visible] == 0).all()
print(weights)
```

| 查询 | 掩码后的分数 | 对应权重，保留四位小数 |
|---|---|---|
| Q0 | 0.5, −∞, −∞, −∞ | 1, 0, 0, 0 |
| Q1 | 0.3, 0.7, −∞, −∞ | 0.4013, 0.5987, 0, 0 |
| Q2 | 0.2, 0.4, 0.6, −∞ | 0.2693, 0.3289, 0.4018, 0 |
| Q3 | 0.1, 0.3, 0.5, 0.8 | 0.1746, 0.2133, 0.2605, 0.3516 |

全因果注意力的 Q3 能读四项。如果滑动窗口只保留含自身在内的两项，Q3 只读 K2、K3，需在两项上重新归一化。可以把 `visible` 换成 `visible.triu(diagonal=-1)` 再试一次。

## 多个头如何放进同一批

设 B 为批量、S 为序列长度、H 为头数、D 为头维度。普通多头注意力把投影后的宽度 H×D 拆开，再把头轴移到序列轴之前。每个头独立计算上面的权重，最后把各头的结果拼回同一位置。每个头可以学到不同的关系，训练并没有预先给它们分配语法或语义标签。

| 阶段 | 形状 | 例子 |
|---|---|---|
| Q、K、V 分别投影 | [B,S,H×D] | [1,3,8] |
| 分头、交换轴 | [B,H,S,D] | [1,2,3,4] |
| 每头的分数 | [B,H,S,S] | [1,2,3,3] |
| 与 V 相乘 | [B,H,S,D] | [1,2,3,4] |
| 转回位置优先、拼接并投影 | [B,S,H×D] | [1,3,8] |

下面的教学层可以在 CPU 上运行。最后一个断言验证因果性，修改末尾输入不会改变前两个位置的输出。

```python
import torch
from torch import nn
from torch.nn import functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        def split_heads(t):
            return t.reshape(batch, length, self.heads, -1).transpose(1, 2)

        q, k, v = map(split_heads, self.qkv(x).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(batch, length, width))

layer = MultiHeadAttention(8, 2)
x = torch.randn(1, 3, 8)
y = layer(x)
x[:, -1] += 10
assert y.shape == (1, 3, 8)
torch.testing.assert_close(y[:, :2], layer(x)[:, :2])
```

## 为什么 KV 头数影响推理容量

如果 4 个查询头各有自己的 K/V，就要保存 4 对。分组查询注意力（GQA）让多个查询头读同一对 K/V。两组各含两个查询头时，Q0、Q1 读第一对，Q2、Q3 读第二对。每个查询仍独立计算权重。同样的 D 和精度下，这一层的 KV 存储减半。

全注意力预填充的逻辑分数格有 S² 个。长度 512 到 2048，元素数从 262144 增到 4194304。实际内核可以[分块计算](/flashattention/00-overview/overview/)，无需把整个矩阵存到显存。逐步生成时，新位置只需一行查询，历史 K/V 仍要读取。[下一篇计算这份历史需要多少字节](/vllm/02-dl-fundamentals/04-kv-cache-concept/)。
