---
title: "项目结构"
description: "沿三份源文件统计收集与对照调用，区分生成次数、层数和注意力后端的选择与写回。"
weight: 1
---

打开[作者演示脚本](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/example/blend.py#L45-L106)，先数它为同一条问题做了多少次 `generate` 调用。假设拼好模板后 `doc_chunk_ids` 有 N 个片段。脚本依次收集 N 次，再对组合提示运行两次，因此这一段是 **N+2 次调用**。一次生成可以跨多个模型前向。

## 三个入口串起一次比较

| 文件 | 第一次读先看哪里 | 带着什么往下找 |
|---|---|---|
| [example/blend.py](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/example/blend.py#L51-L106) | 逐段收集、切掉模板边界、沿序列拼接 | 每层的 `hack_kv` 到 `old_kvs` |
| [llama.py](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L329-L376) | 模型的层循环与解码层 | 本层 status、当前 positions 和原始位置 |
| [xformers.py](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L198-L245) | 检查层与后续层不同的赋值 | `imp_indices` 与写回前后的行数 |

{{< trace >}}
title: "脚本对同一提示运行两次"
actors: ["脚本", "模型循环", "注意力后端"]
steps:
  - from: 0
    to: 1
    label: "按片段收集 N 次"
    detail: "打开 collect，关闭 check。每个片段都经过模型，脚本取各层张量。"
  - from: 1
    to: 0
    label: "取回每层的副本"
    detail: "按序列维拼接，写入模型的 old_kvs。完整输入还要核对模板和分词边界。"
  - from: 0
    to: 1
    label: "运行融合请求"
    detail: "关闭 collect，开启 check，传入组合输入和 suffix_len。"
  - from: 1
    to: 2
    label: "状态 1 选择，2 更新"
    detail: "检查层挑出行号，后续层按这些下标覆盖旧值。"
  - from: 1
    to: 0
    label: "返回生成文本"
    detail: "记录第一次整段调用的输出及首 token 计时。"
  - from: 0
    to: 1
    label: "运行完整对照"
    detail: "输入不变，关闭两个开关。比较时必须使用同一个时间起点。"
{{< /trace >}}

三个常见误读都可以在脚本里查清。片段列表含有起始与问题片段，不宜把 N 直接当成检索文档数。脚本固定遍历 32 个层，换模型前要核对实际层数。脚本实际保护的后缀长度还受到[列表长度表达式](./06-xformers-backend.md)的影响。

[数据结构](./02-data-structures.md) · [其他源码和工程服务](../appendix/A-code-index.md)
