---
title: "KV 融合算法"
description: "追踪 B 和问题 Q 怎样从五个位置压成两行，又如何按原下标写回 K、V 并参与注意力。"
weight: 3
---

承接[检查层选择](./02-hkvd-selection.md)。A、B、C、D 是文档，Q 是本次问题。后续层只收到 B、Q 两行输入，原下标为 `[1, 4]`。**把查询压成两行，和把两份新 KV 放回五个位置，是两个方向相反的操作。**

## 从五行取出两行

{{< stateboard >}}
title: "相同的原下标用于位置、隐藏状态和残差"
rows: ["原下标", "隐藏状态", "残差"]
steps:
  - title: "检查前"
    detail: "五列依次对应 A、B、C、D 和问题 Q。h 表示隐藏状态，r 表示残差。"
    cells: [["0", "1", "2", "3", "4"], ["hA", "hB", "hC", "hD", "hQ"], ["rA", "rB", "rC", "rD", "rQ"]]
    focus: []
  - title: "选中文档 B 和问题 Q"
    detail: "注意力后端取出相应的查询，解码层对齐残差，模型循环保留同一批位置。"
    cells: [["0", "1", "2", "3", "4"], ["hA", "hB", "hC", "hD", "hQ"], ["rA", "rB", "rC", "rD", "rQ"]]
    focus: [[0, 1], [0, 4], [1, 1], [1, 4], [2, 1], [2, 4]]
  - title: "下一层的输入"
    detail: "紧凑张量只有前两格。行 0 属于原位置 1，行 1 属于原位置 4。后面三格仅用于对照。"
    cells: [["1", "4", "·", "·", "·"], ["hB", "hQ", "·", "·", "·"], ["rB", "rQ", "·", "·", "·"]]
    focus: [[0, 0], [0, 1]]
{{< /stateboard >}}

注意看三处调用。[注意力后端](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L211-L222)保存 `imp_indices` 并筛选查询。[解码层](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L258-L267)筛选残差，[模型循环](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L367-L376)筛选位置。只要有一处拿错原下标，张量形状仍可能相同，内容却错位。

## 从两行写回五个位置

在检查后的层（`status == 2`），两行隐藏状态投影出两行新的 K、V。下面把文档旧值和问题的待写位置分开标记。

{{< stateboard >}}
title: "两行新 KV 写到 1 和 4，完整上下文仍有五列"
rows: ["位置", "K", "V"]
steps:
  - title: "准备目标"
    detail: "问题位置 4 需要新值。待写只表示不会依靠这里的旧值，实际缓冲需已分配。"
    cells: [["A·0", "B·1", "C·2", "D·3", "Q·4"], ["KA", "KB", "KC", "KD", "待写"], ["VA", "VB", "VC", "VD", "待写"]]
    focus: [[0, 1], [0, 4]]
  - title: "按原下标覆盖"
    detail: "紧凑行 0 写 B，紧凑行 1 写 Q。两行分别来自偏差筛选与后缀保护。"
    cells: [["A·0", "B·1", "C·2", "D·3", "Q·4"], ["KA", "新KB", "KC", "KD", "新KQ"], ["VA", "新VB", "VC", "VD", "新VQ"]]
    focus: [[1, 1], [2, 1], [1, 4], [2, 4]]
  - title: "重用其余三列"
    detail: "A、C、D 沿用原值。两行查询与合并后的整段 KV 做注意力，实际可见范围还受掩码限制。"
    cells: [["A·0", "B·1", "C·2", "D·3", "Q·4"], ["KA", "新KB", "KC", "KD", "新KQ"], ["VA", "新VB", "VC", "VD", "新VQ"]]
    focus: [[1, 0], [1, 2], [1, 3], [2, 0], [2, 2], [2, 3]]
{{< /stateboard >}}

用标量代替每个位置的一对向量，可以直接检查写回方向。

```python
old = [10, 20, 30, 40, None]
new = [21, 51]
indices = [1, 4]
for row, position in enumerate(indices):
    old[position] = new[row]
assert old == [10, 21, 30, 40, 51]
```

[原型后端](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L232-L245)对 `key_old` 和 `value_old` 分别做索引赋值。检查层本身保留全量新 KV，部分覆盖发生在后续层。即使文档只选 1/4，完整 KV、两行新值和筛选工作区仍然占空间，不能按 25% 推算峰值显存。

## 两行查询可以看到哪些列

原型的右下对齐掩码只接收两行与五列的长度关系。第一行会按倒数第二个位置读到列 3，第二行读到列 4。第一行实际来自 B（原位置 1），因此它还可能看到 C、D。这一点与按原下标严格执行的因果掩码不同。沿[矩形掩码的例子](../00-prerequisites/02-attention-mechanism.md)检查边界，再用[完整前向对照](../appendix/E-benchmarks.md)评估误差。
