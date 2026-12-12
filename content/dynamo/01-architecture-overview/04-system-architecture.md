---
title: "一次请求穿过哪些组件"
weight: 4
description: "追踪 R7 如何从客户端到达 worker，并通过前端把两段文本写回原连接。"
---

客户端只需知道前端 HTTP 地址。Frontend 将消息转换为后端可处理的输入。请求经过路由选择合适实例，worker 调用本地推理引擎产生结果，frontend 将令牌或文本组织成客户端所需的响应。运行时负责命名、发现和组件间通信。Planner 等可选组件执行独立的容量决策。

## 一条请求和两条返回消息

假设用户向一个聚合部署发来一条聊天请求，模型最终输出“你好”。图中前端和路由器是两个逻辑职责，部署时可能位于同一进程。客户端只访问前端 HTTP 地址。

{{< trace >}}
title: "请求 R7 的去程和回程"
actors: ["客户端", "前端", "路由器", "Worker"]
steps:
  - from: 0
    to: 1
    label: "提交 R7"
    detail: "POST 请求包含模型名和消息，客户端开启流式响应。"
  - from: 1
    to: 2
    label: "准备输入并选路"
    detail: "前端按后端需要准备输入。路由器从已发现的候选实例中选择。"
  - from: 2
    to: 1
    label: "选中实例 W"
    detail: "若启用前缀感知，路由还会参考缓存位置和活动负载。"
  - from: 1
    to: 3
    label: "调用 W"
    detail: "前端经内部 RPC 发送本次输入，W 把它交给自己的引擎。"
  - from: 3
    to: 1
    label: "返回第一项"
    detail: "示例假设这一项已经能解出一个可见字符。"
  - from: 1
    to: 0
    label: "写回“你”"
    detail: "前端把可见增量组织成客户端所需的 SSE 事件。"
  - from: 3
    to: 1
    label: "返回下一项"
    detail: "后端继续执行同一请求，前端无需再次挑选 worker。"
  - from: 1
    to: 0
    label: "写回“好”并结束"
    detail: "最后一段和终止事件沿原来的客户端连接写回。"
{{< /trace >}}

## Namespace 和组件地址

命名空间隔开组件的逻辑成员集合。两个独立的服务即使都叫 backend.generate，若 namespace 不同，client 读到的实例也会不同。命名空间是服务发现范围，访问控制需要另行按部署配置。例如 [cookbook.echo.generate](/dynamo/02-runtime-layer/04-component-system/) 是自定义端点的名字，客户端先等它下面的实例。成员变化由发现后端传递，不需要每收到一个文本增量都查询一次。

## 流式管道的处理方向

如果 W 已产生结果但客户端看不到“你”，先对照前端收到第一项、产生可见文本及写到 HTTP 连接的时刻。若前端尚未收到任何项，再查引擎队列或内部 RPC。缓存事件独立更新索引，不能当作本次请求已完成的证据。

[系统架构](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md) · [KV 路由](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/kv-aware-routing.md)
