---
title: "分布式通信与数据传输导读"
slug: "readme"
description: "比较发现、请求、事件三个运行时平面，再追踪一次 KV 交接。默认 TCP 请求和 ZMQ 事件可独立配置。模型数据使用哪种传输取决于后端与设备。"
weight: -1
---

同一个节点地址可以出现在几种用途不同的通信里。按启动参数挑选对应的阅读路径。

1. 单机 file 发现配默认请求和事件通道时，读[通信基础](/dynamo/05-distributed-communication/01-distributed-comm-basics/)、[三个平面](/dynamo/05-distributed-communication/02-three-plane-architecture/)和[TCP 返回路径](/dynamo/05-distributed-communication/06-tcp-pipeline/)。
2. 若明确启用了 [etcd](/dynamo/05-distributed-communication/03-etcd-integration/) 或 [NATS](/dynamo/05-distributed-communication/04-nats-integration/)，再看租约或订阅失效的行为。
3. 分离部署加读 [NIXL](/dynamo/05-distributed-communication/05-nixl-data-transfer/)，用后端实际完成记录核对 KV 到达。

[上一章 · KV 缓存与路由导读](/dynamo/04-kv-cache-system/readme/) · [下一章 · Python 运行时与端点导读](/dynamo/06-python-sdk/readme/)
