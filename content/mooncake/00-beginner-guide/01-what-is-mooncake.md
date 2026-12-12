---
title: "Mooncake 能给一次请求提供什么"
weight: 1
description: "用同一本手册的两次提问，区分交接当前请求与留存可复用的前缀。"
---

假设用户上传一本手册，第一次问“怎么安装”，第二次问“怎么卸载”。第一次，负责读提示的机器已经完成预填充，另一台机器接着生成回答。让后者从头再读会重复计算，把已算好的键和值（KV）送过去则要消耗带宽。Mooncake 的 Transfer Engine 提供数据传输能力，推理框架的连接器决定何时发、发哪些块、写到哪里。

如果很多请求都会用那份文档，可以让引擎把 KV 写进 Mooncake Store。后来接到请求的实例先查有哪些连续前缀块可用，再把它们读回设备。Store 的 Master 管位置，由客户端和存储节点交换数据。[Store 设计](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/store/mooncake-store.md)

论文中的 Kimi 系统同时考虑队列、KV 位置和延迟目标。v0.3.14 的开源 Conductor 把缓存事件整理成可查询的前缀索引，路由器可以据此选择实例。[论文](https://www.usenix.org/conference/fast25/presentation/qin) · [开源 Conductor](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/index.md)

| 需求 | 需要留下什么 | 何时可以检验 |
|---|---|---|
| 继续第一次回答 | 源块在交接期间有效，目标设备有可写位置 | 传输成功后，查看解码端实际使用了哪些块 |
| 第二次提问复用手册 | 写者发布可查询的副本，后续实例使用相容的分块与键 | 查询命中后再核对读回量和剩余计算 |

第二个问题如果把不同的内容插到了手册前面，即使文档本身相同，连续可复用的前缀也会改变。先读[两次使用的差异](/mooncake/00-beginner-guide/02-core-concepts/)，或从[单机 put/get](/mooncake/00-beginner-guide/03-quick-start-tutorial/)验证存储，再对照[同一份 KV 的两条数据路径](/mooncake/02-architecture/02-request-lifecycle/)。
