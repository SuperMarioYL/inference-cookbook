---
title: "投机解码"
weight: 1
description: "用四个草稿位置比较首次拒绝和全部接受，按每轮实际提交数核算投机解码成本。"
---

目标模型平时每次解码推进一个位置。投机解码先用成本较低的方法起草几个可能的后续 token，再让目标模型一次检查多个位置。要判断值不值得，先问这一轮**真正交给用户多少个新 token**，然后除以提议、验证和整理结果的总耗时。

## 一个被拒绝的候选会影响谁

已有上下文相同，草稿依次为 a、b、c、d。它们是在前一个候选成立的前提下继续生成的。如果 c 被拒绝，即使 d 自己看似合理，也不能照搬到另一段上下文后面。

{{< stateboard >}}
title: "在第 3 个草稿位置停下"
rows: ["草稿", "验证", "提交"]
steps:
  - title: "一次验证四项"
    detail: "目标模型检查多个候选位置。第 5 格留给全通过时可能多采的一项。"
    cells: [["a", "b", "c", "d", "·"], ["·", "·", "·", "·", "·"], ["·", "·", "·", "·", "·"]]
    focus: [[0, 0], [0, 1], [0, 2], [0, 3]]
  - title: "第三项被拒绝"
    detail: "a、b 通过，第三处给出替代 x。丢弃依赖 c 的 d。本轮认可 2 个草稿，提交 3 个输出。"
    cells: [["a", "b", "c", "d", "·"], ["通过", "通过", "拒绝", "丢弃", "·"], ["a", "b", "x", "·", "·"]]
    focus: [[1, 2], [1, 3], [2, 2]]
  - title: "另一轮全部通过"
    detail: "从相同起点考虑另一种可能。草稿四个都被接受，目标模型还能给出下一项 y。"
    cells: [["a", "b", "c", "d", "·"], ["通过", "通过", "通过", "通过", "额外"], ["a", "b", "c", "d", "y"]]
    focus: [[2, 0], [2, 1], [2, 2], [2, 3], [2, 4]]
{{< /stateboard >}}

这是一条链上的普通示例，假设没有遇到停止符、输出长度上限或其他截断条件。若采用候选树，同一深度可能有多个备选。每条候选只依赖自己的祖先，验证时要限制兄弟分支互相可见。计算工作按检查的候选计，输出按最终选中的那条路径计。

## 为什么随机采样不能只检查两个 ID 是否相等

在经典逐位置拒绝采样中，用 q 表示草稿分布，p 表示目标分布。草稿抽到 x 后，以 `min(1, p(x)/q(x))` 的概率接受。若拒绝，按 `max(p − q, 0)` 重新归一化后的分布取替代项。

例如词表只有 A、B，q 为 [0.8, 0.2]，p 为 [0.5, 0.5]。草稿给 A 时，以 0.625 的概率接受，总共保留 0.8×0.625＝0.5 的质量。B 的 0.2 全部接受。剩下 0.3 的拒绝质量全部补给 B，最终 A、B 各占一半。只写接受概率会漏掉决定最终分布的修正步骤。

贪心验证可以按目标模型选中的最高项逐位置比较。vLLM 有多种验证实现，读源码应确认采样参数和方法。以 [0.33.0 GPU 验证入口](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L250-L295)为例，它处理 logits、草稿和各请求的位置映射，再调用[验证实现](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py)。

## 五个草稿能带来多少输出

假设每一步在此前候选都通过时，下一项继续通过的条件概率恒为 α，最多起草 K 个。第一项能提交的概率是 α，前两项都能提交的概率是 α²。把这些概率相加得到被接受草稿的期望数。按前面不截断的规则，再加一个替代或额外输出。

$$
E[A] = \sum_{i=1}^{K} \alpha^i,\qquad E[C]=1+E[A]
$$

```python
from math import isclose

alpha, k = 0.8, 5
accepted = sum(alpha**i for i in range(1, k + 1))
committed = 1 + accepted
round_cost = k * 0.1 + 1.0
assert isclose(accepted, 2.68928)
assert isclose(committed, 3.68928)
print(round(committed / round_cost, 2))  # 2.46
```

这个速度比假设每个草稿耗时为普通解码的一成，整轮目标验证等于一次普通解码，且忽略控制开销。实际验证更多位置可能变慢，还可能挤占其他请求可用的 KV。实测应以总提交数除以总时间，并记录首次拒绝出现在哪个位置。同一平均接受率不一定对应相同的有效前缀长度。

## 选择草稿来源

| 方法 | 从哪里得到候选 | 验证前先检查 |
|---|---|---|
| n-gram | 已有序列中重复出现的片段 | 提示里是否有可用重复历史 |
| 独立草稿模型 | 较小模型逐步提议 | 词表、模型配对、权重与 KV 开销 |
| EAGLE 系列 | 目标模型特征和配套的草稿头 | 具体版本所需的特征层、权重与位置对应 |

下面是两个独立部署例子。使用模型前先检查设备和版本支持，按模型加载与首轮预热、稳定负载分开计时。比较同一目标模型的基线，固定提示、并发、输出上限与采样参数。

## 投机解码配置与使用

### 离线的 n-gram 示例

字符串中重复出现的 token 序列可以提供草稿候选，无需额外草稿模型。下面固定目标模型和方法，实际是否受益取决于可匹配的历史与验证成本。

```python
from vllm import LLM, SamplingParams

model = LLM(
    model="Qwen/Qwen3-0.6B",
    speculative_config={
        "method": "ngram",
        "num_speculative_tokens": 5,
        "prompt_lookup_max": 4,
    },
)
result = model.generate(["red blue red blue red blue"], SamplingParams(max_tokens=16))
print(result[0].outputs[0].text)
```

### 在线服务中使用单独的草稿模型

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 2048 \
  --speculative-config '{"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":5}'
```

两种方法使用相同的聊天或补全 HTTP 路径。EAGLE 需要能和目标模型配套的草稿 head。按发行版核对方法名及模型配对。[n-gram 示例](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/features/speculative_decoding/n_gram.md) · [草稿模型部署](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/features/speculative_decoding/draft_model.md) · [EAGLE 部署](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/features/speculative_decoding/eagle.md)

## 参考资料

1. [Speculative Decoding 原论文](https://arxiv.org/abs/2211.17192)
2. [EAGLE 论文](https://arxiv.org/abs/2401.15077)
3. [Medusa 论文](https://arxiv.org/abs/2401.10774)
4. [vLLM 0.33.0 投机解码文档](https://docs.vllm.ai/en/v0.33.0/features/speculative_decoding/)

[继续比较权重精度和运行开销](/vllm/05-advanced-topics/02-quantization/)。
