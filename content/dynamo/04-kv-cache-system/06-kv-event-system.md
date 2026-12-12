---
title: "KV 事件如何更新路由视图"
weight: 6
description: "在相同的 96 个输入位置上对照驱逐事件之前的估计和执行时的实际命中。"
---

worker 生成可复用 KV 或驱逐旧块时可以发布事件。路由器把事件用于索引，将“哪些前缀在哪个 worker 上可用”的估计提供给后续请求。事件传送的是元信息，GPU 上的 KV 张量保留在相应的引擎或存储层。

例如 P1 先报告创建前两块，随后报告驱逐第二块。在两条事件之间到达的请求可能看到不同的可复用长度。若事件流不可用，要先确定配置。按上游说明，显式 `--no-router-kv-events` 可从路由决策预测缓存。未提供所需事件且没有启用预测时，KV 模式可能只按负载评分。

1.6.2 事件平面默认 ZMQ，NATS 是配置选项。引擎自身的事件发布与 Dynamo 运行时分发可以有不同端点。诊断宜从 worker 发布、路由接入、索引更新到真实后端命中逐段核对。

## 创建与驱逐之间的一次查询

假设输入共 96 个 token，每块 16 个，P1 当前有 K1、K2。表中剩余量只按完整块计算，忽略额外的尾部重算。

{{< stateboard >}}
title: "两块重叠的估计为何变成一块命中"
rows: ["时刻", "P1 本地", "路由索引", "本次待算"]
steps:
  - title: "路由查询"
    detail: "路由器查询两块连续重叠，估算还需处理 96 − 32 = 64 个位置。"
    cells: [["选路"], ["K1、K2"], ["K1、K2"], ["预计 64"]]
    focus: [[2, 0], [3, 0]]
  - title: "执行前驱逐"
    detail: "P1 需要腾出空间，K2 被驱逐，删除事件还在传输。"
    cells: [["事件在途"], ["K1"], ["K1、K2"], ["未检查"]]
    focus: [[1, 0], [2, 0]]
  - title: "请求抵达"
    detail: "后端实际只能复用 K1。按整块假设，本次需要处理 96 − 16 = 80 个位置。"
    cells: [["执行"], ["K1"], ["K1、K2"], ["实际 80"]]
    focus: [[1, 0], [3, 0]]
  - title: "索引更新"
    detail: "下次查询才会看到新的覆盖量。这次请求已经按本地状态开始处理。"
    cells: [["事件送达"], ["K1"], ["K1"], ["实际 80"]]
    focus: [[2, 0]]
{{< /stateboard >}}

## 区分候选重叠、实际命中和节省的计算

排查时同时保存请求 ID、worker、块键、路由重叠量和引擎报告的命中位置数。命中还可能涉及从外层存储回填，结合[块管理器](/dynamo/04-kv-cache-system/05-kv-cache-manager/)和传输时间再判断能否减少总等待。

[事件与无事件模式](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/kv-aware-routing.md) · [路由配置](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md) · [发布器](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/kv_router/publisher/mod.rs)
