---
title: "UCM"
linkTitle: "UCM"
weight: 3
description: "UCM 0.9.1 的 KV 前缀缓存、分层存储、引擎集成与模型增强"
---

两个人向同一本手册提问。第一条请求已经算过手册，第二条还需要从头算吗？如果推理引擎的显存里还有可用副本，可以在设备上复用。若设备已经腾出这块空间，UCM（Unified Cache Manager）可以从外部存储找回符合条件的键和值（KV），放入这次请求分到的设备块。

| 想验证什么 | 从哪里开始 | 读完应能指出 |
|---|---|---|
| 不装环境先算一次 | [两次请求](./01-overview/01-introduction.md) → [KV 用量](./00-prerequisites/02-kv-cache-fundamentals.md) | 哪些位置能复用，多少字节要搬 |
| 看存储返回的真实数据 | [两个主机缓冲区](./02-storage/03-posix-backend.md) | 如何确认两个目标数组逐字节一致 |
| 在服务中区分命中来源 | [外部前缀实验](./01-overview/03-quick-start.md) → [指标](./05-shared-infrastructure/02-metrics-observability.md) | 本地、Host 和文件分别提供了什么 |
| 跟进实现 | [调度步](./00-prerequisites/03-vllm-architecture.md) → [Connector](./04-vllm-integration/02-ucm-connector.md) | 查询结果何时转成可消费的数据 |

以 [UCM v0.9.1 发布说明](https://github.com/ModelEngine-Group/unified-cache-management/releases/tag/v0.9.1) 为基线。[部署前核对引擎和设备](./06-engineering-practice/01-deployment-guide.md)。只有固定前缀复用需求时，可以跳过[稀疏注意力与模型增强](./03-sparse-attention/_index.md)。
