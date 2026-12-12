---
title: "SGLang"
linkTitle: "SGLang"
weight: 2
description: "沿两条共享文档的请求，理解 SGLang 0.5.23 的输入、调度、前缀复用与输出。"
---

先[启动文本服务](/sglang/01-getting-started/02-quick-start/)，用模型列表和一条非空响应核实服务可用。再给两条请求放入同一段前缀，比较[前缀树如何分叉](/sglang/03-memory-cache/10-radix-attention/)与[实际调度了多少个新位置](/sglang/02-core-architecture/06-scheduler-deep-dive/)。

要回答“第二条请求省了多少计算”，应同时看 `device_prefix_len` 和本轮真正送入模型的位置数。[阅读指南](/sglang/00-overview/overview/)给出逐层观察的入口。
