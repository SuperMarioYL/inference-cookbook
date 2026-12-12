---
title: "系统架构"
linkTitle: "系统架构"
weight: 2
description: >
  Mooncake 整体架构设计、请求交接、共享存储与 Conductor 前缀索引
---

同一个请求可以[直接交接源块与目标槽](/mooncake/02-architecture/02-request-lifecycle/)。需要跨请求复用时，再看[对象查询与副本读取](/mooncake/02-architecture/01-system-architecture/)。若正在研究给请求选择实例，单独看 [Conductor](/mooncake/02-architecture/03-conductor-scheduler/) 能提供哪些位置信息。
