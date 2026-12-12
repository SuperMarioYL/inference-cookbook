---
title: "Transformer 架构详解"
description: "从两层因果自注意力找出新增文档影响历史 KV 的位置，并用 PyTorch 验证单向依赖。"
weight: 1
---

如果把商品说明 R 放在手册 M 前面，手册中的同一个词会得到不同的表示。要找出变化从哪里来，只需看相邻两层。为了隔离原因，先假设没有位置编码，手册中每个词的初始向量都不变。

## 从第一层的读取追到第二层的键

设 R 只有一个位置，M 有两个位置 M₁、M₂。解码器用因果自注意力让每个位置读取自己和前面的输入。单独处理 M 时，M₁ 只能读自己。插入 R 后，M₁ 可以同时读 R 和自己。

{{< stateboard >}}
title: "同样的输入向量，第二层为什么不能照搬"
rows: ["阶段", "只读手册", "先读 R"]
steps:
  - title: "进入第 1 层"
    detail: "M₁ 的初始向量相同。先关闭位置编码对比上下文本身的影响。"
    cells: [["M₁ 输入", "可见位置", "下一层输入"], ["1", "·", "·"], ["1", "·", "·"]]
    focus: [[1, 0], [2, 0]]
  - title: "第 1 层读历史"
    detail: "R 的标量是 3，M₁ 为 1。第一次只用 1，第二次对 3 和 1 加权。"
    cells: [["M₁ 输入", "可见位置", "下一层输入"], ["1", "M₁", "·"], ["1", "R、M₁", "·"]]
    focus: [[1, 1], [2, 1]]
  - title: "进入第 2 层"
    detail: "只保留注意力与恒等投影的极简模型中，M₁ 的输出由 1 变为约 2.7616。下一层的 K、V 输入已经不同。"
    cells: [["M₁ 输入", "可见位置", "下一层输入"], ["1", "M₁", "1"], ["1", "R、M₁", "2.7616"]]
    focus: [[1, 2], [2, 2]]
{{< /stateboard >}}

2.7616 的计算见[手册的 CPU 算例](../01-introduction/02-problem-definition.md)。真实 Transformer 还包含归一化、残差和前馈网络，不能把上面的数字当成真实模型输出。

## 一个解码层到底做了哪些事

以先归一化的解码器为例。只画 M₁ 这个位置，其他位置的键和值从注意力分支进入。残差把原来的表示保留到加法处。

```mermaid
flowchart TB
    X["本层输入 x"] --> N["归一化后投影 Q、K、V"]
    N --> A["因果自注意力"]
    R["上文 R 的 K、V"] -->|"仅新输入有这条边"| A
    A --> M["相加得到 h"]
    X -->|"残差 x"| M
    M --> F["归一化和逐位置前馈"]
    M -->|"残差 h"| Y["相加后传给下一层"]
    F --> Y
```

前馈网络在每个位置上分别变换特征。它可以改变 M₁ 的表示，却不直接去别的位置取词。图中让 R 影响 M₁ 的入口是注意力。这也是[选择性重算](../02-theory/01-core-concepts.md)要补回的上下文依赖。

### 用 PyTorch 验证一次跨位置影响

下面用内置层，输入维度 4、两个头，每个头处理两个分量。保持网络参数相同，只改提示中的前一个位置。布尔掩码为真的格子在这个接口中表示禁止读取。

```python
import torch

torch.manual_seed(7)
layer = torch.nn.TransformerEncoderLayer(
    d_model=4, nhead=2, dim_feedforward=8, dropout=0.0,
    batch_first=True, norm_first=True
).eval()
x = torch.randn(1, 3, 4)
causal = torch.ones(3, 3, dtype=torch.bool).triu(1)
with torch.no_grad():
    reference = layer(x, src_mask=causal)
    changed = x.clone()
    changed[:, 1, 0] += 2
    result = layer(changed, src_mask=causal)
torch.testing.assert_close(reference[:, 0], result[:, 0])
assert not torch.allclose(reference[:, 2], result[:, 2])
```

这里借用一个带掩码的自注意力层来隔离依赖。位置 0 看不见改动的 1，所以输出不变。位置 2 能读到它，本例输出随之改变。完整模型还需要嵌入层、多层变换、输出头与采样。

## 一个查询头对应几份缓存

固定 8 个查询头，按 KV 共享方式分组。下表只比较相同层数、序列长度、头维度和数据类型下的 K、V 有效载荷。

| 结构 | 查询头怎样使用键和值 | 独立的 KV 头数 | 相对容量 |
|---|---|---:|---:|
| MHA，多头注意力 | 各头独立 | 8 | 1 |
| GQA，分组查询 | 前四个查询头共用一组，后四个共用另一组 | 2 | 1/4 |
| MQA，多查询 | 八个查询头共用同一组 | 1 | 1/8 |

每个头可产生不同的输出。把各头结果在特征维上拼接，再由输出投影回到残差所需的宽度。后续筛选如果压缩了行数，残差也要按相同下标取行，详见[层间数据传递](../04-implementation/04-llama-model.md)。

## 加回位置信息

有些结构把位置向量加到词向量上。本文跟踪的 LLaMA 原型将旋转位置编码（RoPE）用在每层的 Q、K 上。固定两份未旋转向量时，一起平移它们不会改变旋转引入的相对角度。若上文已经让隐藏状态发生变化，单靠旋转无法把它们变回去。

下一步先[手算一行注意力](./02-attention-mechanism.md)，再看[原始 K 与已旋转 K 的区别](../05-algorithms/01-rope-recovery.md)。
