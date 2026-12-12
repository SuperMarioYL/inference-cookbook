---
title: "NATS 与可选通信平面"
weight: 4
description: "用一条离线期间的驱逐事件说明普通订阅、队列组和可回放流的差异。"
---

Dynamo 可以选用 NATS 承载请求或事件。1.6.2 的运行时默认请求传输为 TCP，默认事件传输为 ZMQ。若部署改用 NATS，应分别查 `DYN_REQUEST_PLANE` 与 `DYN_EVENT_PLANE`，确认 broker 所负责的流量。

例如部署保留 TCP 请求而通过 NATS 发布 KV 事件，broker 出现问题时模型请求仍可能通过 TCP 到达 worker，但路由器的缓存视图可能落后。应分别验证真实生成请求和事件订阅，并核对 frontend、worker 的 namespace 与 NATS 服务连接。需要回放事件时，核对发布者使用的 stream、保留策略和订阅方式。

## 事件发布订阅和持久化的区别

假设路由器断线时，P1 恰好发布“移除 K2”。重连并不自动回答断线期间发生了什么。

{{< stateboard >}}
title: "订阅恢复后还能拿到旧事件吗"
rows: ["发生的事", "即时订阅", "保留并可回放"]
steps:
  - title: "两边都在线"
    detail: "为比较两种能力，假设两个订阅者都收到了第一次创建事件。"
    cells: [["创建 K2"], ["有 K2"], ["有 K2"]]
    focus: [[1, 0], [2, 0]]
  - title: "订阅暂时离线"
    detail: "发布者发出了删除。右侧假定已配置覆盖该主题的持久流，消息仍在保留期内。"
    cells: [["删除 K2"], ["未收到"], ["事件保留"]]
    focus: [[1, 0], [2, 0]]
  - title: "重新连接"
    detail: "普通即时订阅不补此前的消息。右侧只有在消费者位置和投递策略允许时才能回放。"
    cells: [["恢复"], ["需重建"], ["可补删除"]]
    focus: [[1, 0], [2, 0]]
{{< /stateboard >}}

Core NATS 的普通订阅可以将同一消息发给多个在线订阅者。属于同一个队列组的成员则分担消息。队列组解决“哪名成员处理”，不能替代 JetStream 的保留与回放设置。这里的对照展示传输能力，不能由选择 NATS 直接推断当前 Dynamo 发布方已经创建了持久流。

## 按实际订阅关系排查

先记录本部署请求与事件平面分别选了什么传输。接着确认发布和订阅两端处于同一 namespace，最后检查订阅建立前的消息是否按选定方式保留。若配置仅使用 Core NATS 的即时发布订阅，客户端重连可能需要重新建立状态。

[请求与事件传输配置](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md) · [NATS 客户端](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/transports/nats.rs) · [路由事件配置](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md)
