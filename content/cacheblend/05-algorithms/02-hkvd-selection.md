---
title: "HKVD 选择算法"
description: "手算五个位置的 V 偏差和筛选预算，区分筛选得到的文档位置与必算的输入后缀。"
weight: 2
---

想象手册在提示里占四个位置 A、B、C、D，后面接一个问题 Q。新检索到的内容改变了手册的上文。预算只够重算一个文档位置，但接下来仍然要算两行。多出的一行是什么？

## 用检查层决定下一层的工作量

如果每层都跑一次完整前向再挑出变化最大的行，省下的计算就已经做完了。作者原型在一个较早的检查层比较新旧 **V**。每个文档位置只留下一个分数，等于这个位置上所有 KV 头、所有维度的新旧 V 差值的平方和。例如只有一个维度相差 2，其他差值均为零，分数就是 4。

{{< mechanism "cacheblend-hkvd-bars" >}}

图中四个分数是教学数据。B 得分 4.0，排第一。Q 是输入末尾的问题，必须参加计算，不占文档名额。下标从零开始，所以要把 B 的 1 和 Q 的 4 一起传给下一层。这里用字母 Q 代表问题，代码中的 `query` 则是注意力的查询张量。

## 用五个位置复算

下面只用 Python 演示[原型选择逻辑](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L204-L221)。用已求出的分数代替张量计算。假设后缀长度正确且为正，分数互不相同。

```python
scores = [0.1, 4.0, 0.3, 0.2]
ratio = 0.25
suffix_len = 1
count = int(len(scores) * ratio)
ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
# 按分数挑选，再按原文顺序送入下一层。
document = sorted(ranked[:count])
suffix = list(range(len(scores), len(scores) + suffix_len))
imp_indices = document + suffix
assert imp_indices == [1, 4]
```

将比例改成 0.16 时，`int(4 × 0.16)` 向下取整为 0，这个极短例子只剩 Q。25% 用来说明预算的分母，16% 是[这份模型代码](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L300-L310)中的初值。两者都不能代替具体任务上的质量实验。

### 为什么要单独核对后缀

这里还没有生成回答。低分的文档位置有旧值可用，而问题是本次请求要求模型处理的输入。后端只保护调用方传入的最后 `suffix_len` 行。作者演示脚本恰好传了 1，多 token 问题需要[另查脚本的计数方法](../04-implementation/06-xformers-backend.md)。

下一步把相同的 `[1, 4]` 交给[融合与写回](./03-kv-fusion.md)，检查为什么两行查询可以配合五行 KV 继续算。
