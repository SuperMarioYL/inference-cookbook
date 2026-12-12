---
title: "发现、请求与事件三个通信平面"
weight: 2
description: "按实例、事件、请求三类标识定位故障，跟踪一条晚到的 KV 事件。"
---

同一组 frontend 和 worker 同时有三种流量。发现记录可能的通信对象，请求传递本次调用的数据，事件发布可独立消费的状态变化。分离部署的 KV 数据量通常远大于请求元信息，后端可以另行使用 NIXL 等传输路径。

| 平面 | 在 1.6.2 中怎样选择 | 看到故障时先查什么 |
|---|---|---|
| 发现 | 裸机通常使用 etcd，单机快速开始显式使用 file，Operator 环境使用 Kubernetes。 | 上下游是否处于同一命名空间、是否看到实例。 |
| 请求 | `DYN_REQUEST_PLANE` 默认 TCP，也可配置 NATS。 | worker 已注册时，调用能否连上其实际请求地址、是否有响应。 |
| 事件 | `DYN_EVENT_PLANE` 默认 ZMQ，也可配置 NATS。 | KV 事件发布者、订阅者和路由器索引是否同步。 |

假如请求可以正常生成，但路由多次选到没有相同缓存的 worker，先看事件与索引。如果 frontend 从来没有发现任何后端，先看发现层。更换 RPC 传输不会自动改变 KV 跨设备的传输方式。

## 如何跟踪一个请求穿过三个平面

{{< trace >}}
title: "一次晚到的事件不必阻塞当前 RPC"
actors: ["Worker", "发现后端", "路由器", "前端"]
steps:
  - from: 0
    to: 1
    label: "登记地址"
    detail: "发现后端记录可服务的实例 W。"
  - from: 1
    to: 2
    label: "更新候选"
    detail: "路由器现在可以把 W 纳入选择。假设一条新的缓存事件仍在途中。"
  - from: 3
    to: 2
    label: "为 R7 选路"
    detail: "本次查询看不到最新的块。"
  - from: 2
    to: 3
    label: "选中 W"
    detail: "假设 W 是唯一可用候选。视图仍未更新也不妨碍这次选择。"
  - from: 3
    to: 0
    label: "发出 RPC"
    detail: "输入沿请求通道抵达。W 还会核实自己的实际缓存状态。"
  - from: 0
    to: 2
    label: "事件此时送达"
    detail: "索引现在才获知这个可复用块。后面的请求才有机会使用新估计。"
  - from: 0
    to: 3
    label: "返回 R7"
    detail: "返回项属于本次 RPC，独立于事件订阅。"
{{< /trace >}}

发现后端短时不可用、事件晚到和 RPC 连接中断是三种不同故障。用端点名和实例 ID 查发现记录，用块键与摄入时间查事件，用请求 ID 查实际转发给谁。这个顺序比只观察一个 `/health` 响应更能说明请求在哪一段停下。

[官方通信平面说明](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md) · [运行时配置](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/reference/components/runtime-configuration.mdx)
