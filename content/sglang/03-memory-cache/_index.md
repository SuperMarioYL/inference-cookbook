---
title: "内存与缓存篇"
linkTitle: "内存与缓存篇"
weight: 3
description: "从每个位置的字节数追到前缀索引、请求行、物理槽和可驱逐叶子。"
---

| 问题 | 进入哪一层 |
|---|---|
| 4096 个位置要占多少显存 | [按 KV 头数估算容量](/sglang/03-memory-cache/09-kv-cache-basics/) |
| 两份文档能共用到哪里 | [按同一棵树找分叉](/sglang/03-memory-cache/10-radix-attention/) |
| 第二个请求实际读了哪些槽 | [从请求行到设备索引](/sglang/03-memory-cache/11-memory-pool/) |
| 请求结束后为何仍然占空间 | [从解锁到驱逐](/sglang/03-memory-cache/12-eviction-policy/) |
