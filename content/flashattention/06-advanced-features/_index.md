---
title: "高级特性"
linkTitle: "高级特性"
weight: 6
description: >
  因果遮蔽、KV Cache、GQA/MQA 与 FP8 支持
---

| 同一条新查询 | 先回答的问题 | 例子 |
| --- | --- | --- |
| 可见范围 | 可以读取哪些历史位置 | [2×5 的末行看见五项](/flashattention/06-advanced-features/01-causal-and-masking/) |
| KV 共享 | 这个查询头用哪一套 K、V | [四个 Q 头共用一个 KV 头](/flashattention/06-advanced-features/03-gqa-mqa/) |
| 物理位置 | 逻辑序号通过哪个页表项寻址 | [第 256 号位置进入第二页](/flashattention/06-advanced-features/02-kv-cache-inference/) |
| 表示精度 | 小权重在转换后还剩多少 | [FP8 舍入](/flashattention/06-advanced-features/04-fp8-support/) |

这些例子分别固定其他条件。FP8 篇使用 FA3 Hopper 的独立路径。
