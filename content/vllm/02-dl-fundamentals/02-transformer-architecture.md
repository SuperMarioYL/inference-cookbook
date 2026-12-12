---
title: "Transformer 架构详解"
weight: 2
description: "从一组四位置输入运行一个因果解码块，追踪归一化、残差、位置、分头与门控前馈。"
---

给模型四个位置，最后一个位置怎样读取前三个位置的信息？在 Transformer 的同一层中，注意力负责跨位置组合，前馈网络逐位置处理。两个子层都有旁路，让原始表示与新结果相加。

## 先确定是哪种 Transformer

循环网络要等前一个隐状态才能计算下一个。自注意力在输入已经给定时，可以同时算出多个位置的查询。生成下一个尚未确定的 token 仍要等待此前的采样。

| 结构 | 输入之间怎样交流 | 用途示例 |
|---|---|---|
| 编码器 | 每一行可以读取整段可见输入 | 文本表示 |
| 编码器与解码器 | 编码源序列，目标端因果自注意力后还可查询源序列 | 翻译 |
| 仅解码器 | 每行只看当前与过去的位置 | Llama 一类自回归生成 |

本文只展开最后一行的一个预归一化块。四个位置的因果可见区域在[注意力篇](/vllm/02-dl-fundamentals/03-attention-mechanism/)逐行演示。

## 一个解码块的两次相加

```mermaid
flowchart TD
    X["输入 x"] --> N["归一化后做注意力"]
    N --> U["相加得到 u"]
    X -->|保留 x| U
    U --> F["归一化后做前馈"]
    F --> Y["相加得到 y"]
    U -->|保留 u| Y
```

两次相加都要求分支恢复相同形状。设一条序列有 4 个位置，宽度 8。即使前馈层把每行扩到 16 维，回到残差相加处也必须降回 8 维。下一层继续处理这四行。

| 放置方式 | 一次子层的表达式 |
|---|---|
| Pre-Norm | x ＋ 子层(Norm(x)) |
| Post-Norm | Norm(x ＋ 子层(x)) |

LayerNorm 先减均值，再按方差归一化。RMSNorm 使用每行平方均值加一个小量后开方作分母，并应用可学习缩放。以下代码用 PyTorch 的 RMSNorm。

## 在 CPU 上跑通四个位置

示例需要带 `nn.RMSNorm` 的 PyTorch。它使用普通多头因果注意力，先单独看清残差和门控。例子未加位置旋转，也未维护逐步解码缓存。

```python
import torch
from torch import nn
from torch.nn import functional as F

class DecoderBlock(nn.Module):
    def __init__(self, width=8, heads=2, intermediate=16):
        super().__init__()
        self.before_attn = nn.RMSNorm(width)
        self.attn = nn.MultiheadAttention(
            width, heads, bias=False, batch_first=True
        )
        self.before_ffn = nn.RMSNorm(width)
        self.gate_up = nn.Linear(width, 2 * intermediate, bias=False)
        self.down = nn.Linear(intermediate, width, bias=False)

    def forward(self, x):
        n = x.size(1)
        blocked = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
        z = self.before_attn(x)
        context, _ = self.attn(z, z, z, attn_mask=blocked, need_weights=False)
        u = x + context
        gate, up = self.gate_up(self.before_ffn(u)).chunk(2, dim=-1)
        return u + self.down(F.silu(gate) * up)

torch.manual_seed(7)
block = DecoderBlock().eval()
x = torch.randn(1, 4, 8)
with torch.no_grad():
    y = block(x)
    changed = x.clone()
    changed[:, 3, 0] += 2
    assert y.shape == x.shape
    torch.testing.assert_close(y[:, :3], block(changed)[:, :3])
```

这里 `MultiheadAttention` 的布尔掩码把 True 当作禁止访问，所以上三角为 True。改动最后位置，前三行保持原值。如果把掩码去掉，读到未来信息的前三行就可能改变。

{{< stateboard >}}
title: "宽度怎样从 8 扩到 16 再回来"
rows: ["操作", "行数", "每行宽度"]
steps:
  - title: "两头注意力"
    detail: "每头分到 4 维。拼回两个头并做输出投影后，第一次相加可以逐项进行。"
    cells: [["注意力"], ["4"], ["8"]]
    focus: [[2, 0]]
  - title: "并排门与内容"
    detail: "合并投影分出两路，每路各有 16 个分量。"
    cells: [["两路投影"], ["4"], ["16＋16"]]
    focus: [[2, 0]]
  - title: "逐项相乘"
    detail: "门经过 SiLU，按同一分量与内容相乘。不会把两条向量拼成 32 维输出。"
    cells: [["门控"], ["4"], ["16"]]
    focus: [[2, 0]]
  - title: "降维"
    detail: "下投影恢复原宽度，才能与 u 逐项相加。"
    cells: [["残差相加"], ["4"], ["8"]]
    focus: [[2, 0]]
{{< /stateboard >}}

## 位置如何影响分数

绝对位置编码可以加在输入嵌入上。Llama 常用的 RoPE 则让同一层里的 Q 和 K 按各自位置旋转。只看一个二维分量对，设每走一格转 30°。若查询在位置 3，键在位置 1，原先朝向相同，旋转后相差 60°。把它们同时挪到位置 4 和 2，仍差 60°。每个分量对可以采用不同频率。

| 位置对 | 查询旋转 | 键旋转 | 相对角 |
|---|---:|---:|---:|
| 3、1 | 90° | 30° | 60° |
| 4、2 | 120° | 60° | 60° |
| 4、1 | 120° | 30° | 90° |

只改变一侧位置时，点积一般会变化。即使相对角相同，前面层产生的表示也可能因上下文而改变。不能仅靠旋转关系断定两段历史可以直接复用。

## 核对 LLaMA-2-7B 参数量

| 组件 | 公式 | 参数量 |
|------|------|--------|
| Embedding | vocab × hidden | 32000 × 4096 = 131M |
| 每层 Attention Q | hidden × hidden | 4096² = 16.8M |
| 每层 Attention K | hidden × (hidden/n_heads × n_kv_heads) | 4096 × 4096 = 16.8M |
| 每层 Attention V | hidden × (hidden/n_heads × n_kv_heads) | 4096 × 4096 = 16.8M |
| 每层 Attention O | hidden × hidden | 4096² = 16.8M |
| 每层 FFN gate | hidden × intermediate | 4096 × 11008 = 45.1M |
| 每层 FFN up | hidden × intermediate | 4096 × 11008 = 45.1M |
| 每层 FFN down | intermediate × hidden | 11008 × 4096 = 45.1M |
| 每层 Norm | 2 × hidden | 2 × 4096 = 8K |
| LM Head | hidden × vocab | 4096 × 32000 = 131M |

表中这组模型有 32 个查询头和 32 个 KV 头。每层注意力的四个矩阵合计 67,108,864 个参数，门控前馈的三个矩阵合计 135,266,304 个。按 32 层、输入与输出词表权重分开、每层两个 RMSNorm 及末尾一个 RMSNorm 计算。

```python
width, inner, vocab, layers = 4096, 11008, 32000, 32
attention = 4 * width**2
ffn = 3 * width * inner
norms = (2 * layers + 1) * width
total = layers * (attention + ffn) + 2 * vocab * width + norms
print(total, f"{layers * ffn / total:.2%}")
```

总数约 67.38 亿，前馈占约 64%。若使用分组查询，K 和 V 投影的宽度取决于 KV 头数，不能照抄四个方阵的公式。可继续读[注意力与分头](/vllm/02-dl-fundamentals/03-attention-mechanism/)或对照 [vLLM 的 Llama 残差实现](/vllm/04-code-walkthrough/03-model-forward/)。
