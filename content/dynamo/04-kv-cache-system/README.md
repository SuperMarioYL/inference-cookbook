---
title: "KV 缓存与路由导读"
slug: "readme"
description: "后端管理实际 KV，路由器利用事件维护可复用前缀的视图。对照同一个输入在两名 worker 上的命中情况，再看内存压力与驱逐如何改变下一次选择。"
weight: -1
---

同一请求在路由时预计命中 32 个位置，送到实例后可能只剩 16 个。沿这条差值追踪更容易看清各层分工。

1. 先用[每位置字节数](/dynamo/04-kv-cache-system/01-transformer-kv-cache/)和[复用机制](/dynamo/04-kv-cache-system/02-kv-optimization-survey/)分清节省的是内存还是计算。
2. 从[缓存事件](/dynamo/04-kv-cache-system/06-kv-event-system/)走到[索引树](/dynamo/04-kv-cache-system/04-radix-tree-indexing/)，再看[前端如何比较候选](/dynamo/04-kv-cache-system/03-kv-aware-router/)。
3. 最后用[逻辑块与副本](/dynamo/04-kv-cache-system/05-kv-cache-manager/)检查命中后是否还要等数据。

[上一章 · 推理引擎与 worker 导读](/dynamo/03-llm-inference-layer/readme/) · [下一章 · 分布式通信与数据传输导读](/dynamo/05-distributed-communication/readme/)
