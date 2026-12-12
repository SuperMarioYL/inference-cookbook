---
title: "xFormers 后端"
description: "跟踪作者原型的 V 差值、压紧查询、部分写回及脚本后缀计数，并验证掩码和计时边界。"
weight: 6
---

一条新请求里，四个文档位置 A、B、C、D 已有旧 KV，问题 Q 占一个位置。假设只重算 B。进入 xFormers 时，最值得跟踪的是 **查询还剩几行、键值保留几行、每行对应哪个原位置**。

## 先对齐检查层和后续层

{{< trace >}}
title: "从五行查询到两行，再写回原位置"
actors: ["模型循环", "检查层", "下一层", "旧 KV"]
steps:
  - from: 0
    to: 1
    label: "传入五行"
    detail: "状态 1。投影后 query 的首维为 5，新的 K、V 也各有 5 行。"
  - from: 1
    to: 0
    label: "返回两行输出"
    detail: "检查层对文档 V 求差，选 B 并追加输入后缀 Q，记录下标 1、4。查询压成两行，本层 K、V 仍是五行。"
  - from: 0
    to: 2
    label: "传 B、Q 和原位置"
    detail: "隐藏状态、残差、位置都遵循 1、4 的顺序。状态 2 的下一层为这两行做投影。"
  - from: 2
    to: 3
    label: "写入列 1、4"
    detail: "后端按同一索引覆盖 K 和 V。其他三列不变。"
  - from: 3
    to: 2
    label: "提供五行 K、V"
    detail: "查询两行、键值五行。实际能读到哪些列还要检查掩码。"
{{< /trace >}}

[后端的输入重排](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L193-L203)把最后一维拆成头数与每头维度。查询头数可以和 KV 头数不同。做差的两份 V 必须代表同一层、相同文档位置，且 KV 头与维度能逐项对应。

[状态 1](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L204-L222)做三件事。先在 V 的头和特征两个维度上求平方差之和。例如差向量 `[1, 2]` 产生分数 5。再取 top-k 并按原位置排序。最后追加末尾受保护的位置，用合并后的下标筛选 `query`，并写入 `imp_indices`。这里的 [25% 预算](../05-algorithms/02-hkvd-selection.md)只作用于四个文档位置。

[状态 2](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L232-L245)才做部分写回。下面是原型中该分支的核心语句。

```python
if status in [2]:
    imp_indices = cache_fuse_metadata["imp_indices"]
    key_old[imp_indices] = key
    value_old[imp_indices] = value
    key = key_old
    value = value_old
```

因此调试时要区分赋值前后的 `key.shape[0]`。本例从 2 变成 5。完整过程见[两行怎样放回五个位置](../05-algorithms/03-kv-fusion.md)。

## 右下对齐不读取原始下标

`LowerTriangularFromBottomRightMask` 对齐压紧后的 Q 和完整 K。设有两行 Q、四列 K，第一行允许 0、1、2，第二行允许 0 至 3。如果原始查询行对应 2、3，这正是原来的因果边界。若选中的是 1、3，第一行仍可见 2。这是复核非连续筛选误差时要单独检查的地方。[逐格查看矩形掩码](../00-prerequisites/02-attention-mechanism.md)

## 演示脚本保护了多少后缀

[作者的 blend.py](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/example/blend.py#L45-L106)逐段调用 `generate`，从各层取出 `hack_kv`，切掉重复的模板部分，再按提示顺序拼成 `old_kvs`。随后才对同一条组合提示做两次比较。

{{< trace >}}
title: "先收集，再做两次整段对照"
actors: ["blend.py", "模型", "注意力后端"]
steps:
  - from: 0
    to: 1
    label: "逐片段收集"
    detail: "打开 collect，关闭 check。每个片段单独处理一次，脚本把各层结果拼好。"
  - from: 0
    to: 1
    label: "组合输入，开启检查"
    detail: "关闭 collect，开启 check，将脚本计算出的 suffix_len=1 交给模型。"
  - from: 1
    to: 2
    label: "选取与写回"
    detail: "检查层保护最后 1 个位置，后续层使用完整索引。最后一个位置是否覆盖了整个问题需要另算。"
  - from: 1
    to: 0
    label: "返回融合结果"
    detail: "记录文本与从首次调度到第一个输出的时间。"
  - from: 0
    to: 1
    label: "同一输入，关闭检查"
    detail: "关闭两个开关，按普通路径运行对照。"
  - from: 1
    to: 0
    label: "返回对照结果"
    detail: "并排比较文本、计时与实际传入的 token，避免把两次运行的差异直接当成稳定的加速比。"
{{< /trace >}}

请留意[脚本第 49 行](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/example/blend.py#L49)。它计算 `len([q_ids + s_end])`，外面多了一层列表。可用普通 Python 验证这一行的实际效果。

```python
q_ids = [11, 12]
s_end = [21, 22, 23, 24]
last_len = len([q_ids + s_end])  # 作者脚本的表达式
assert last_len == 1
assert len(q_ids + s_end) == 6
```

若完整输入有十个位置，实际传入的 1 仅保护下标 9。若目标是保护最后六个位置，则应保护 4 至 9。前者留下九个候选，后者只留下四个。复现实验时保留原行为并记录这个差异。自行实现时应在**最终送入模型的 token 序列**上核对分界，尤其要检查模板、解码再分词以及分隔符。

这份脚本用 `first_token_time - first_scheduled_time` 计时，不包含首次调度前的排队。部署独立服务时，还需另查[服务的匹配、登记与读取过程](../07-advanced/03-deployment-guide.md)。
