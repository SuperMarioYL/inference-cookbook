---
title: "投机解码"
weight: 4
description: "从候选 A、B、C、D 到提交 A、B、X，手算验证成本并区分草稿模型与 n-gram。"
---

普通解码先决定 A，下一轮再依据 A 决定 B。投机解码先猜出后续一段内容，再用目标模型验证若干位置。一个草稿位置通过了，才允许依赖它的下一个候选继续参与这条路径的提交。

{{< stateboard >}}
title: "四个草稿 token 演算一次验证"
rows: ["候选位置", "草稿", "验证", "已提交"]
steps:
  - title: "先起草四项"
    detail: "A、B、C、D 依次提出。后一个候选依赖前面尚未确认的内容。"
    cells: [["1", "2", "3", "4"], ["A", "B", "C", "D"], ["·", "·", "·", "·"], ["·", "·", "·", "·"]]
    focus: [[1, 0], [1, 1], [1, 2], [1, 3]]
  - title: "前两项通过"
    detail: "目标模型计算多个位置。可提交的前缀从第一项开始连续增长。"
    cells: [["1", "2", "3", "4"], ["A", "B", "C", "D"], ["接受", "接受", "待判", "待判"], ["A", "B", "·", "·"]]
    focus: [[2, 0], [2, 1], [3, 0], [3, 1]]
  - title: "第三项拒绝"
    detail: "在位置 3 写入替代项 X。原来的 D 依赖 C，所以不能在 X 后继续沿用。"
    cells: [["1", "2", "3", "4"], ["A", "B", "C", "D"], ["接受", "接受", "拒绝", "失效"], ["A", "B", "X", "·"]]
    focus: [[2, 2], [2, 3], [3, 2]]
  - title: "进入下一轮"
    detail: "已提交前缀为 A、B、X。接下来从 X 后面重新提议，位置 4 的原草稿不再可用。"
    cells: [["1", "2", "3", "4"], ["·", "·", "·", "重提"], ["·", "·", "·", "·"], ["A", "B", "X", "·"]]
    focus: [[3, 2], [1, 3]]
{{< /stateboard >}}

## 四个候选究竟产生几个输出

| 验证情况 | 通过的草稿 | 额外决定 | 本轮可提交示例 |
|---|---|---|---|
| 第一项就拒绝 | 0 | 在第一处取替代结果 X | X |
| 第三项拒绝 | 2 | 丢弃 C 及依赖它的 D，用 X 替代 | A、B、X |
| 全部接受 | 4 | 有剩余预算时可在末端取额外结果 Y | A、B、C、D、Y |

这里是没有提前 EOS 或长度截断的单链示例。可用下面的程序演算贪心比较。`target` 列出在对应草稿前缀下的目标选择，包括额外位置，首次分歧之后的目标值也不能直接拿来提交。

```python
def verify_greedy(draft, target):
    assert len(target) == len(draft) + 1
    for i, candidate in enumerate(draft):
        if candidate != target[i]:
            return draft[:i] + target[i:i+1]
    return draft + target[-1:]

assert verify_greedy("ABCD", "ABXZY") == "ABX"
assert verify_greedy("ABCD", "ABCDY") == "ABCDY"
```

若是随机采样，要区分草稿分布与目标分布，拒绝后的替代项也要按所选方法决定。[逐位置拒绝采样的手算例子](/vllm/05-advanced-topics/01-speculative-decoding/)解释了为什么不能把上面的贪心判断直接用来保持随机分布。

## 候选从哪里来

- NGRAM 从已经出现的 token 序列中找可接续的片段，不需要独立草稿权重。0.5.23 的[投机解码指南](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/speculative_decoding.mdx)把它列为 CUDA 路径。重复度低时要观察能找到多少候选。
- 独立草稿模型逐步生成，目标模型负责验证。要计入第二份权重、草稿 KV 与提议开销。
- EAGLE 系列结合目标侧特征和配套的预测头构造候选。树形候选会在同一深度保留多个可能的下一项。兄弟节点互不作为对方的历史，只有与已确认前缀一致的一条路径能交回。

## EAGLE 实现

下面采用 0.5.23 文档给出的目标模型和草稿权重，需要具有读取对应 Llama 模型的权限。显式设置候选预算时也要配套设置推测步数与分支宽度。[参数处理](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/arg_groups/speculative_hook.py)

### 配置

```bash
python3 -m sglang.launch_server \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --speculative-algorithm EAGLE \
    --speculative-draft-model-path lmsys/sglang-EAGLE-LLaMA3-Instruct-8B \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 4 \
    --speculative-num-draft-tokens 16 \
    --speculative-token-map thunlp/LLaMA3-Instruct-8B-FR-Spec/freq_32768.pt \
    --mem-fraction-static 0.7 \
    --cuda-graph-max-bs-decode 8 \
    --dtype float16
```

`--speculative-num-steps` 是推进草稿的步数，分支宽度受 top-k 控制，验证候选总量另由 draft token 预算约束。不能把预算 16 当作“本轮输出 16 个”。可在[前向模式](/sglang/04-batching-scheduling/16-forward-modes/)中对照 TARGET_VERIFY 和 DRAFT_EXTEND_V2。

## 如何由提交长度计算每个输出 token 的成本

记录每轮最终提交的输出 token 数，以及 proposal、verify 和控制流的总耗时。假设常规解码平均每个 token 需 10 ms，而一次投机轮耗时 16 ms 并平均提交 2 个 token。同一负载下，教学估算是每个输出 token 8 ms、速度比 1.25。若只平均提交 1 个，成本上升到 16 ms。这个算例用于解释为何接受率高也不必然获得线性加速。

把代码、翻译和摘要请求分组，固定目标模型与采样设置，各自记录接受长度分布和端到端延迟。相同草稿长度下，EAGLE 额外执行草稿模型，n-gram 花时间查询已有序列。

把每轮的实际提交数加总，再除以包含提议与验证的总时间。若一轮耗 16 ms 只提交 1 个，另一轮同样耗 16 ms 提交 3 个，合起来是 32/4＝8 ms 每个。对基线 10 ms 而言才是 1.25 倍。实际部署还要一起比较多用户下的等待和峰值显存。
