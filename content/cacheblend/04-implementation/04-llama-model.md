---
title: "LLaMA 模型实现"
description: "在后端、解码层和模型循环中追踪同一组 1、4 下标，用可运行的小例子检查隐藏状态、残差和位置。"
weight: 4
---

检查层把五行输入缩成两行之后，下一层怎样知道两行各属于哪个 token？在作者实现中，查询、残差和位置的筛选发生在三个函数里。三者必须使用同一份 `imp_indices`。

## 先核对三处索引

假设手册 A、B、C、D 后面是问题 Q。检查层选择 B，Q 是受保护的后缀，原位置为 1、4。以下示意用字母表示真实张量的行标签。

{{< stateboard >}}
title: "检查层筛选后，三组数据要同时对齐"
rows: ["变量", "查询输出", "残差", "位置"]
steps:
  - title: "检查前"
    detail: "五列都以原文位置为准。这里的查询输出行展示筛选前的候选行标签。"
    cells: [["0", "1", "2", "3", "4"], ["A", "B", "C", "D", "Q"], ["rA", "rB", "rC", "rD", "rQ"], ["0", "1", "2", "3", "4"]]
    focus: [[0, 1], [0, 4]]
  - title: "检查层选择查询"
    detail: "后端只保留 B、Q 两行查询。解码层的残差与模型循环的位置还要分别跟上。"
    cells: [["0", "1", "2", "3", "4"], ["·", "B", "·", "·", "Q"], ["rA", "rB", "rC", "rD", "rQ"], ["0", "1", "2", "3", "4"]]
    focus: [[1, 1], [1, 4]]
  - title: "下一层接收紧凑张量"
    detail: "有效行只有两行。第 0 行是原 B，第 1 行是原 Q。完整的 K、V 仍然需要单独保留。"
    cells: [["行 0", "行 1", "·", "·", "·"], ["B", "Q", "·", "·", "·"], ["rB", "rQ", "·", "·", "·"], ["1", "4", "·", "·", "·"]]
    focus: [[3, 0], [3, 1]]
{{< /stateboard >}}

| 发生位置 | 本层改变了什么 | 错位会影响哪里 |
|---|---|---|
| [XFormersImpl.forward](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L211-L222) | 以选中位置索引 query | 此层真正产生输出的行 |
| [LlamaDecoderLayer.forward](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L248-L270) | 状态 1 下对 residual 取同行 | 残差相加时是否仍是同一个词 |
| [LlamaModel.forward](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L350-L376) | 离开检查层后筛选 positions | 下一层给新 Q、K 使用的位置 |

## 只看形状抓不到顺序错误

```python
tokens = ["A", "B", "C", "D", "Q"]
indices = [1, 4]
residual = ["r" + word for word in tokens]
hidden_rows = [tokens[i] for i in indices]
residual_rows = [residual[i] for i in indices]
assert list(zip(hidden_rows, residual_rows, indices)) == [
    ("B", "rB", 1), ("Q", "rQ", 4)
]
```

只把 `residual_rows` 的次序反转，行数不会改变，最后的断言却会失败。调试时可以用同样的思路记录每层的原下标。检查后的层还需要把新 K、V 放回旧位置，见[写回过程](../05-algorithms/03-kv-fusion.md)。

[上一节的层状态](./03-state-machine.md) · [下一节的旋转与收集](./05-llama-attention.md)
