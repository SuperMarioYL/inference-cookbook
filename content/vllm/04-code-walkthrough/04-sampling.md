---
title: "采样过程"
weight: 4
description: "从四个分数亲手算出温度、top-k 与 top-p 的结果，用恰好到阈值的例子检查边界。"
---

[前向](/vllm/04-code-walkthrough/03-model-forward/)结束后，每条需要生成内容的请求得到一行 logits。它们是词表中各个 ID 的原始分数，可以有负数，也不必加起来等于 1。采样器依据该请求的参数选出 ID，随后才由前端解码为文本。

## 同一组分数，温度能改变什么

设词表只有 A、B、C、D，分数为 [2.0, 1.0, 0.5, 0.1]。温度 T 大于 0 时，将各项除以 T 后再做 softmax。为避免指数溢出，下面先减去最大值，这不改变结果。

```python
from math import exp, isclose

def probabilities(scores, temperature):
    assert temperature > 0
    peak = max(scores)
    weights = [exp((v - peak) / temperature) for v in scores]
    total = sum(weights)
    return [w / total for w in weights]

for t in (0.5, 1, 2):
    p = probabilities([2, 1, 0.5, 0.1], t)
    assert isclose(sum(p), 1)
    print(t, [round(v, 4) for v in p])
```

| 温度 | A | B | C | D |
|---:|---:|---:|---:|---:|
| 0.5 | 0.8282 | 0.1121 | 0.0412 | 0.0185 |
| 1 | 0.5745 | 0.2114 | 0.1282 | 0.0859 |
| 2 | 0.4056 | 0.2460 | 0.1916 | 0.1569 |

T 升高后最高项的概率从约 83% 降到 41%，排序不变。各行以未舍入值校验总和。`temperature=0` 走贪心选择，直接取最大项，不能把零代入分母。

## 候选数和累计概率是两种限制

这次换成方便心算的一组已排序概率。两种过滤都从相同原始分布独立出发。若同时设置多个参数，应按后端的实际执行顺序计算。

{{< stateboard >}}
title: "同一组概率经过 top-k 和 top-p"
rows: ["候选", "原概率", "累计", "采样概率"]
steps:
  - title: "原分布"
    detail: "四项相加为 1。累计一行按从大到小的顺序计算。"
    cells: [["A", "B", "C", "D"], ["0.5", "0.3", "0.15", "0.05"], ["0.5", "0.8", "0.95", "1"], ["0.5", "0.3", "0.15", "0.05"]]
    focus: [[1, 0], [1, 1], [1, 2], [1, 3]]
  - title: "只用 top-k=2"
    detail: "留下 A、B，原质量为 0.8。把两项分别除以 0.8。"
    cells: [["A", "B", "C", "D"], ["0.5", "0.3", "0.15", "0.05"], ["0.5", "0.8", "0.95", "1"], ["0.625", "0.375", "0", "0"]]
    focus: [[3, 0], [3, 1]]
  - title: "只用 top-p=0.9"
    detail: "A、B 的累计值只有 0.8，加入 C 后达到 0.95，因此保留前三项再归一化。"
    cells: [["A", "B", "C", "D"], ["0.5", "0.3", "0.15", "0.05"], ["0.5", "0.8", "0.95", "1"], ["0.5263", "0.3158", "0.1579", "0"]]
    focus: [[2, 2], [3, 0], [3, 1], [3, 2]]
{{< /stateboard >}}

### 累计恰好到阈值时

考虑另一组概率 0.40、0.25、0.15、0.10、0.05、0.03、0.02。前四项累计恰好为 0.90，p=0.9 时第四项留下，第五项不再加入。教学代码使用十进制数，将累加误差与判断条件分开。

```python
from decimal import Decimal

def nucleus(sorted_probs, threshold):
    total = Decimal(0)
    kept = []
    for value in sorted_probs:
        kept.append(value)
        total += value
        if total >= threshold:
            break
    return [value / total for value in kept]

p = list(map(Decimal, "0.40 0.25 0.15 0.10 0.05 0.03 0.02".split()))
assert len(nucleus(p, Decimal("0.90"))) == 4
boundary = list(map(Decimal, "0.5 0.25 0.125 0.125".split()))
assert len(nucleus(boundary, Decimal("0.75"))) == 2
```

0.33.0 的 [PyTorch 过滤路径](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/sample/ops/topk_topp_sampler.py#L524-L565)反过来从小到大排序。在已应用 top-k 的分数上计算概率，删去累计不超过 1−p 的低概率尾部，并至少保住最高项。以第二个断言为例，尾部两项合计 0.25，正好可以删掉。浮点表示、并列项和后端选择会影响边界测试，调试时保存原始 logits 和实际参数。

## 同批请求如何分别选取

{{< stateboard >}}
title: 同一批里两个请求各自采样
rows: ["请求 A", "请求 B"]
steps:
  - title: "交回 logits"
    detail: "两行分别对应请求 A 和 B，三列是候选 token。"
    cells: [["1", "4", "2"], ["3", "1", "2"]]
    focus: [[0, 0], [1, 0]]
  - title: "A 取最大值"
    detail: "A 使用 greedy，logit 为 4 的第二列胜出。"
    cells: [["·", "选中", "·"], ["3", "1", "2"]]
    focus: [[0, 1]]
  - title: "B 保留两个候选"
    detail: "B 使用 top-k=2。第一和第三列进入随后的随机采样。"
    cells: [["·", "选中", "·"], ["候选", "·", "候选"]]
    focus: [[1, 0], [1, 2]]
  - title: "各自得到输出"
    detail: "假设 B 本次抽到第三列，执行结果根据请求 ID 返回。"
    cells: [["·", "选中", "·"], ["·", "·", "选中"]]
    focus: [[0, 1], [1, 2]]
{{< /stateboard >}}

读图时把三列看作同一张词表里的 ID 0、1、2。A 得到 ID 1。B 只保留 ID 0 和 2，图中抽到 2 是一次可能结果。一次前向复用了权重计算，采样历史和参数仍按请求维护。

## 调试时先比较哪一份分布

| 观察对象 | 它回答的问题 |
|---|---|
| 原始 logits 或 logprobs | 模型在相同上下文下给了什么分数 |
| 处理后的 logits | 语法限制、重复惩罚或温度改变了哪些候选 |
| 可采集合 | 被过滤掉的 ID 是否还有机会入选 |
| 实际 ID 和返回的 logprobs | 本次抽中了谁，返回数据按何种模式计算 |

重复惩罚可考虑已出现的 token，频率惩罚关心出现次数，存在惩罚关心是否出现。比较两次生成时先固定模板、输入 ID 与已有输出历史，再查处理器和随机状态。所请求的 logprobs 可能来自处理前或处理后的分布，不能一律用它复原实际抽样概率。

从 [Sampler.forward](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/sample/sampler.py#L129-L158)看所保留的分数，再读[温度和取样分支](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/sample/sampler.py#L291-L365)与[处理器和惩罚](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/sample/sampler.py#L436)。[输出处理](/vllm/04-code-walkthrough/05-output-processing/)解释为什么得到 ID 后客户端还可能看不到字。
