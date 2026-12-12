---
title: "状态机"
description: "用三层对照表解释普通解码、完整预填充、检查层与后续重算层分别做什么。"
weight: 3
---

模型从提示中选出少数位置后，后面的层怎样知道该算哪几行？作者原型把当前层的计算方式放在 `temp_status` 中，把具体行号放在 `imp_indices` 中。二者分别回答“做什么”和“在哪些位置做”。

## 三层之间发生了什么

以[默认检查层配置](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L300-L310) `check_layers=[1]` 为例。索引从 0 开始，所以检查发生在第二个解码层。沿用四个文档位置和一个问题，假设本次筛选保留文档 B 和问题 Q。

{{< stateboard >}}
title: "同一组层，三种前向路径"
rows: ["层索引", "融合状态", "普通预填充", "普通解码"]
steps:
  - title: "处理完整输入"
    detail: "普通预填充与融合预填充都先处理五行。普通解码在本例只传入刚采样的一个 token。"
    cells: [["0", "1", "2"], ["0", "·", "·"], ["0", "·", "·"], ["−1", "·", "·"]]
    focus: [[1, 0]]
  - title: "检查层选位置"
    detail: "状态 1 的层从完整输入产生新值，筛选后只有 B、Q 两行查询。普通路径不做这次筛选。"
    cells: [["0", "1", "2"], ["0", "1", "·"], ["0", "0", "·"], ["−1", "−1", "·"]]
    focus: [[1, 1]]
  - title: "后续层写回"
    detail: "状态 2 沿用下标 1、4。普通预填充仍算五行，普通解码仍投影当前输入，读取历史并追加 KV。"
    cells: [["0", "1", "2"], ["0", "1", "2"], ["0", "0", "0"], ["−1", "−1", "−1"]]
    focus: [[1, 2], [3, 2]]
{{< /stateboard >}}

每一行是一次独立的执行情形。`−1` 表示普通解码的路径，当前输入仍需经过每层的 Q、K、V 投影。把它理解成“只读缓存”会漏掉新位置的计算。

| 状态 | 本层做的事 | 读代码时看什么 |
|---|---|---|
| 0 | 完整预填充 | 每个输入位置都参加计算，是否另外保存数据由 `collect` 控制 |
| 1 | 比较新旧 V，留下查询行 | `imp_indices` 包含入选文档位置和指定的后缀 |
| 2 | 计算保留行并更新旧缓存 | 新 KV 只有两行，写回目标仍保留五个位置 |
| −1 | 按普通解码路径处理新输入 | 检查历史长度、当前输入和本轮写入位置 |

## 在代码里核对状态

[模型循环](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L330-L376)先按是否有预填充元数据设置初值，再在开启 `check` 时按层号切换。下面的 Python 只演示单个检查层和普通解码，不处理混合批次。

```python
def layer_states(layers, *, prefill, check_at=None):
    if not prefill:
        return [-1] * layers
    if check_at is None:
        return [0] * layers
    return [0 if i < check_at else 1 if i == check_at else 2
            for i in range(layers)]

assert layer_states(3, prefill=True, check_at=1) == [0, 1, 2]
assert layer_states(3, prefill=True) == [0, 0, 0]
assert layer_states(3, prefill=False) == [-1, -1, -1]
```

在[模型循环](./04-llama-model.md)观察层号和输入行数，再到[后端](./06-xformers-backend.md)看分数与候选如何改变下一层。
