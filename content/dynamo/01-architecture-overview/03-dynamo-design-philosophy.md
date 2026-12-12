---
title: "Dynamo 设计理念"
weight: 3
description: "解释服务发现、缓存事件和请求为何分开，并用同一负载判断路由与分离部署的代价。"
---

同一个模型部署在两名 worker 上。P1 计算过一份手册，P2 没有。只做轮询时，重复问题可能落到 P2。只看缓存时，P1 又可能排起长队。Dynamo 的前端把候选实例、缓存位置与在途负载组合起来，让后端继续负责实际的模型计算。

## 前端知道什么

在 1.6.2 的一组典型部署里，发现服务提供候选地址，事件通道传播缓存变化，请求通道传递本次输入和返回项。三者可以独立更新。一个实例仍然在线，先前的某份缓存却可能已经不在。

{{< trace >}}
title: "路由器怎样得知一个块出现又消失"
actors: ["P1", "事件通道", "索引", "路由器"]
steps:
  - from: 0
    to: 1
    label: "发布块 A"
    detail: "P1 先有可复用的完整块，再发布变更信息。"
  - from: 1
    to: 2
    label: "A 加入 P1"
    detail: "索引把 P1 记录为拥有 A 的实例。"
  - from: 0
    to: 1
    label: "P1 释放 A"
    detail: "驱逐消息已出发，还没抵达索引。"
  - from: 3
    to: 2
    label: "查 A"
    detail: "这次查询仍可能看到 P1，执行时却已经不能复用。"
  - from: 1
    to: 2
    label: "移除成员"
    detail: "索引接到驱逐消息，后续查询更新。"
{{< /trace >}}

如果路由视图和后端实际命中不一致，先对齐这个时间窗口。要确认流量是否走不同的通道，可以从[运行时的三个通信平面](/dynamo/05-distributed-communication/02-three-plane-architecture/)入手。

## 为什么把后端接口和运行时分开

Python 服务可以声明自己的处理函数，运行时负责端点成员、调用与异步结果。用[字符串回显](/dynamo/06-python-sdk/03-service-decorators/)可核对这一层。若接入 vLLM 或 SGLang，模型输入格式、模板和 KV 交接仍由具体集成决定。Rust 异步运行时也需要 CPU 时间，拆开业务任务和后台任务不会自动消除资源竞争。

前端可以只传递交接描述，让连接器管理设备间 KV 的实际搬运。能否直接访问对端 GPU、是否借助主存、何时允许目标使用，取决于设备与后端协议。参见 [NIXL 的描述与完成](/dynamo/05-distributed-communication/05-nixl-data-transfer/)。

## 怎样判断多加一层值得

| 关心的问题 | 用同一条请求轨迹比较 |
|---|---|
| 路由是否省了预填充？ | 各 worker 实际复用的 token、排队时间与客户端首 token 延迟。 |
| 分离后解码是否更平稳？ | 聚合与分离时的逐 token 间隔，分别记录 P/D 排队与 KV 传输时间。 |
| 增加设备后容量如何变化？ | 在同一服务延迟目标下，测每秒能完成多少请求，记录 GPU 数、模型与并行布局。 |

例如一条几乎不重复的短提示，缓存查询可省的计算很少。已经到达带宽上限的分离部署还可能因交接多等一段。先用同一模型和请求轨迹得到聚合执行的基准，再只改变路由或部署方式。[Dynamo 体系结构](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md) · [KV 路由](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/kv-aware-routing.md)
