---
weight: 1
title: "Mooncake 阅读指南"
description: "按对象、块号或分片选择 Mooncake 的实验与源码阅读路径。"
---

选一项可以实际记录的结果，沿它追到对应的源码。

- **一个对象的字节**。从[单机实验](/mooncake/00-beginner-guide/03-quick-start-tutorial/)保存 key 和读回长度，沿[副本发布](/mooncake/03-mooncake-store/02-master-service/)和[调试断点](/mooncake/03-mooncake-store/06-code-debug-traces/)判断为什么一份写过的对象仍可能暂不可读。
- **一条模型请求的块号**。先对照[直传与共享](/mooncake/02-architecture/02-request-lifecycle/)。直传时记录 [P 的源块](/mooncake/12-code-walkthrough/01-prefill-request-trace/)和 [D 的目标槽](/mooncake/12-code-walkthrough/02-decode-request-trace/)，共享时查[跨请求副本](/mooncake/12-code-walkthrough/03-kvcache-lifecycle/)。
- **最后一个完成的切片**。沿[任务拆分](/mooncake/04-transfer-engine/03-data-transfer-impl/)、[路径选择](/mooncake/05-tent/01-design-overview/)和[基准统计](/mooncake/09-performance/01-benchmarking/)确定等待集中在哪条通路。只有引擎侧实验才能说明最终首字延迟。

还在选择 API 时，查[版本说明](/mooncake/quality_fix_report/)。要了解训练权重分发或 MoE，则从 [P2P Store](/mooncake/06-p2p-store/01-overview-and-api/) 与[专家并行](/mooncake/07-expert-parallelism/01-overview/)分别进入。
