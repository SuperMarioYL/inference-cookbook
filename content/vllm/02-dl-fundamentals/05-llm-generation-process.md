---
title: "LLM 生成过程"
weight: 5
description: "从四个输入位置生成 A、B、C，沿前向、采样、停止和缓存写入做一次可运行的逐轮演算。"
---

给模型四个提示 token，要求最多生成一个新 token。模型一次前向就能完成。它读入四个位置，用最后一个位置的分数选出 A。只有还需要下一个输出时，才把 A 当输入送回去。

## 从预填充到解码

预填充（prefill）把输入提示转换为逐层的 KV，并计算用于预测后续内容的表示。普通解码（decode）每次再处理一个位置。下图固定一条请求，没有命中前缀、分块或投机解码。

{{< stateboard >}}
title: 哪一轮计算了刚采样出的 token
rows: ["前向输入", "KV 长度", "本轮采样"]
steps:
  - title: 提示词进入模型
    detail: 预填充读取 4 个位置，用末行分数采样 A。输出上限为 1 时，到此就结束。
    cells: [["4 个位置"], ["4"], ["A"]]
    focus: [[0, 0], [1, 0]]
  - title: 输入 A
    detail: 下一轮才为 A 写 K 和 V，然后从新的 logits 采样 B。
    cells: [["A"], ["5"], ["B"]]
    focus: [[0, 0], [1, 0]]
  - title: 输入 B
    detail: 缓存扩到 6 个位置，本轮的输出 C 可以先返回给用户。
    cells: [["B"], ["6"], ["C"]]
    focus: [[0, 0], [2, 0]]
{{< /stateboard >}}

每一行都有自己的时间含义。第一行是送进模型的内容，第二行是本次前向写完的 KV 长度，第三行是采样结果。如果输出上限为 1，停在第一帧即可。

{{< trace >}}
title: "首个输出怎样成为下一轮输入"
actors: ["引擎", "模型", "KV 池", "采样器"]
steps:
  - from: 0
    to: 1
    label: "位置 0 到 3"
    detail: "引擎把提示词的四个 ID 和位置送入模型。"
  - from: 1
    to: 2
    label: "写四个位置"
    detail: "各层写入这四个位置的键和值。因果掩码限制每一行可读的范围。"
  - from: 1
    to: 3
    label: "末行分数"
    detail: "用最后一个提示位置的隐藏状态得到词表分数。"
  - from: 3
    to: 0
    label: "选出 A"
    detail: "A 可以交给输出处理器。达到长度上限或命中停止条件时，生成到此结束。"
  - from: 0
    to: 1
    label: "位置 4 输入 A"
    detail: "若请求仍在运行，调度器再给它一个位置。"
  - from: 2
    to: 1
    label: "读旧 KV"
    detail: "新查询结合前四个位置和 A 的键值。模型也为 A 写入自己的 KV。"
  - from: 1
    to: 3
    label: "新分数"
    detail: "这次使用 A 所在位置的分数。"
  - from: 3
    to: 0
    label: "选出 B"
    detail: "检查停止条件，决定是否再用 B 做输入。"
{{< /trace >}}

## 用一段程序检查停止边界

下面用固定候选替代大模型，只演练单条请求的控制流。末尾的 EOS（序列结束标记）不显示给用户。返回的记录列出每次前向读入的位置，包含首个提示位置 0。

```python
def run(prompt, candidates, limit):
    assert prompt and limit >= 0
    inputs = list(prompt)
    cache, output, calls = [], [], []
    stream = iter(candidates)
    for _ in range(limit):
        position = len(cache)
        calls.append((position, inputs))
        cache.extend(inputs)
        token = next(stream)
        if token == "<eos>":
            break
        output.append(token)
        inputs = [token]
    return output, cache, calls

prompt = list("abcd")
assert run(prompt, "ABC", 0)[2] == []
assert run(prompt, "ABC", 1) == (["A"], prompt, [(0, prompt)])
out, cache, calls = run(prompt, "ABC", 3)
assert out == list("ABC") and cache == list("abcdAB")
assert calls == [(0, prompt), (4, ["A"]), (5, ["B"])]
assert run(prompt, ["<eos>"], 3)[0] == []
```

若单独实现了预填充并采样首个输出，后面的循环最多只剩 `limit - 1` 次。vLLM 还会考虑上下文上限、停止 ID 和前端字符串匹配，详见[输出处理](/vllm/04-code-walkthrough/05-output-processing/)。

## 模型怎样只计算一个新位置

对照上图第二次前向。为便于手算，取头数 2，每头 4 维。旧键有 4 个位置，新输入 A 投影后形状为 [1,1,8]。要将它拆成 [批量, 头数, 位置数, 头维度] 才能沿位置轴与旧键拼接。

```python
import torch

def heads(t):
    return t.reshape(1, 1, 2, 4).transpose(1, 2)

q, k, v = (heads(torch.randn(1, 1, 8)) for _ in range(3))
old_k, old_v = torch.randn(2, 1, 2, 4, 4)
keys = torch.cat([old_k, k], dim=2)
values = torch.cat([old_v, v], dim=2)
weights = (q @ keys.transpose(-1, -2) / 2).softmax(-1)
assert weights.shape == (1, 2, 1, 5)
assert (weights @ values).shape == (1, 2, 1, 4)
```

这里只演示一个层的注意力。在只有一个新位置且没有补齐格的例子中，列出的五个键都可见。真实服务可以通过[块表](/vllm/03-core-modules/01-paged-attention/)读取分散的历史，避免每步都复制整个旧张量。一次解码合入 32 条请求时，每条仍各算一个新位置，但同一层权重可以被更多位置共同使用。

## 怎样从分数选出 ID

模型会给词表每项打分。把分数除以正温度再做 softmax，可改变分布的集中程度。贪心直接选最高项。若要随机采样，可限制候选数（top-k）或累计概率（top-p）。

| 候选 | 初始概率 | 累计 | k=3 时重算 | p=0.9 时重算 |
|---|---:|---:|---:|---:|
| A | 0.40 | 0.40 | 0.4706 | 0.4211 |
| B | 0.30 | 0.70 | 0.3529 | 0.3158 |
| C | 0.15 | 0.85 | 0.1765 | 0.1579 |
| D | 0.10 | 0.95 | 0 | 0.1053 |
| E | 0.05 | 1.00 | 0 | 0 |

两种限制分别作用于原分布。前三项只有 0.85，所以 p=0.9 还要留下 D，再将四项分别除以 0.95。[采样篇](/vllm/04-code-walkthrough/04-sampling/)会验证累计值恰好等于阈值时的行为。
