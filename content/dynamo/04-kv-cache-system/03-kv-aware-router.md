---
title: "如何从两名 worker 中选择 KV 路由目标"
weight: 3
description: "用固定的六块提示观察排队时间如何抵消缓存重叠，再追踪前端与路由器的调用。"
---

一条请求包含六个等长块 A 到 F。P1 已经缓存 A、B，P2 一个也没有。该选谁？先假设两边都能处理本模型，缓存都在设备上，每个剩余块的预填充都要 2 ms，其他开销相同。图中“用”表示复用，“算”表示本次计算。

{{< mechanism "dynamo-route" >}}

## 一个可以复算的例子

P1 需要算四块，P2 需要算六块。若两侧等待相同，P1 的优势是 4 ms。让 P1 多等 6 ms，预计耗时就变成 `6 + 4 × 2 = 14 ms`，超过 P2 的 12 ms。改变的是活动工作带来的等待，缓存内容始终相同。

这个线性估算让我们能手算选择何时反转。实际块耗时与批量、输入长度和设备状态相关。Dynamo 1.6.2 的路由代价会结合重叠、活动预填充与解码负载，具体参数见[评分说明](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/kv-aware-routing.md)。

## 路由一次需要哪些输入

{{< trace >}}
title: "一次内部选路与真实执行"
actors: ["前端", "路由器", "索引", "P2"]
steps:
  - from: 0
    to: 1
    label: "提交输入"
    detail: "前端接收用户的 HTTP 请求，将规范化后的输入交给路由逻辑。"
  - from: 1
    to: 2
    label: "查六个块"
    detail: "索引按前缀关系估计各候选 worker 能复用多少。"
  - from: 2
    to: 1
    label: "P1 两块，P2 零块"
    detail: "这是索引视图。实际块仍由对应的 worker 及其存储组件维护。"
  - from: 1
    to: 0
    label: "选 P2"
    detail: "沿用图中最后一种情况，活动工作使 P1 的预期成本更高。"
  - from: 0
    to: 3
    label: "转交本次推理"
    detail: "此图将前端和路由逻辑画成两个职责。外部客户端只与服务 HTTP 入口通信。"
  - from: 3
    to: 0
    label: "返回生成结果"
    detail: "核对 P2 的真实命中、排队和首项返回，才能判断本次选择的效果。"
{{< /trace >}}

[缓存事件](/dynamo/04-kv-cache-system/06-kv-event-system/)提供的估计可能晚于引擎实际状态。没有事件时，先确认是否显式使用基于路由历史的预测，否则部署可能只依据负载评分。若采用分离部署，选择预填充实例之后还要完成 [P/D 交接](/dynamo/03-llm-inference-layer/05-disaggregated-serving/)，这一段和路由器查索引分别计时。

[KV 路由代价与事件](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/kv-aware-routing.md) · [参数与事件配置](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md) · [P/D 请求路径](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/disaggregated-serving.md)
