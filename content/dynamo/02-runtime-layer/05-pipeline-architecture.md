---
title: "Pipeline 架构"
weight: 5
description: "以一条输入与两项返回说明流的类型和处理方向，并追踪客户端中断后谁负责停止生成。"
---

一次聊天可以只输入一条消息，随后收到多项增量。Dynamo 的 Pipeline 将请求数据、响应流和控制状态放在同一次调用中。定位“已经收到第一段，为什么没有下一段”时，先把两条方向不同的路径画出来。

{{< trace >}}
title: "同一请求的去程与回程"
actors: ["调用方", "前端", "处理阶段", "Worker"]
steps:
  - from: 0
    to: 1
    label: "提交 R7"
    detail: "调用方提交一条消息，前端建立这次调用的上下文。"
  - from: 1
    to: 2
    label: "组织输入"
    detail: "示例中的处理阶段负责把聊天消息转换成后端需要的表示。"
  - from: 2
    to: 3
    label: "发送模型输入"
    detail: "下游只接收一次输入，返回值可以是一条流。"
  - from: 3
    to: 2
    label: "产生第一项"
    detail: "结果先到处理阶段，仍需转换为可见增量。"
  - from: 2
    to: 1
    label: "返回增量 A"
    detail: "处理阶段将结果交还前端。"
  - from: 1
    to: 0
    label: "写回 A"
    detail: "前端将 A 写到客户端连接。"
  - from: 3
    to: 2
    label: "产生第二项"
    detail: "同一次调用又有结果，沿同一条回程处理。"
  - from: 2
    to: 1
    label: "返回增量 B"
    detail: "现在前端已经收到第二项。"
  - from: 1
    to: 0
    label: "写回 B 并结束"
    detail: "调用方可以将两个片段组合为 AB。"
{{< /trace >}}

## 输入与输出各自有几项

[`pipeline.rs`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/pipeline.rs#L36-L102) 给出了下面的类型别名。`SingleIn<T>` 是带上下文的一份输入，`ManyOut<U>` 表示能继续产出项目的流。调用返回流只是获得了读取结果的入口，产生后续项目时仍可能失败。

| 输入 | 单项输出 | 流式输出 |
|---|---|---|
| 单项 | UnaryEngine | ServerStreamingEngine，图中的 R7 |
| 流 | ClientStreamingEngine | BidirectionalStreamingEngine |

在去程里前端是数据源、worker 消费输入。到了回程，数据由 worker 产生。Operator 可以在两个方向做不同转换。若在日志中记录 R7 的上下文标识、当前载荷类型和第几项，就能看出阻塞发生在接收后端项、转为可见文本，还是写回客户端。实际部署允许将若干处理步骤放在同一进程。

## A 之后客户端断开

{{< trace >}}
title: "谁还在处理 R7"
actors: ["客户端", "前端", "运行时", "引擎"]
steps:
  - from: 0
    to: 1
    label: "断开连接"
    detail: "已输出 A，不再需要后面的 B。"
  - from: 1
    to: 2
    label: "取消请求"
    detail: "前端更新本请求的 AsyncEngineContext，通知与它关联的下游调用。"
  - from: 2
    to: 3
    label: "收到停止信号"
    detail: "worker 可以观察 is_stopped()。收到信号本身并不能说明引擎已经停止计算。"
  - from: 3
    to: 3
    label: "停止并清理"
    detail: "后端按自身协定终止后续工作，释放仍由该请求持有的资源。"
{{< /trace >}}

`stop_generating()` 请求停止后续生成，可能仍有已产生的结果待取。`kill()` 表达更强的终止意图，实际行为取决于后端。只有通过 `link_child` 等方式关联的子请求才沿该父子关系传播。检查[取消传播契约](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/fault-tolerance/request-cancellation-architecture.md)，把“收到取消”和“实际停止”分别记录。
