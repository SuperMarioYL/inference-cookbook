---
title: "从调度器跟踪一个外部缓存块"
description: "用同一条请求的两个分片区分实际读文件、主机直接供数、设备复制和执行端等待。"
weight: 2
---

以 `Cache|Posix` 为例，调度器先算出本地已处理的 token 数，向 UCM 询问还能从外部补上多少连续前缀。分配目标块后，connector 把请求与目标块的对应关系交给 worker。worker 组织 load；存储层可以从 Host cache 或 POSIX 后端供数。满足该路径要求的等待条件后，模型才消费对应 KV。

{{< trace >}}
title: "Host 有 A，B 需要从文件读回"
actors: ["调度器", "执行端", "Host", "文件"]
steps:
  - from: 0
    to: 1
    label: "下发两块的目标"
    detail: "调度器汇总查询结果，执行端拿到本次请求的映射。箭头携带块描述。"
  - from: 1
    to: 2
    label: "请求 A 和 B"
    detail: "执行端向存储管线发起加载。此刻两个设备槽都还不能读。"
  - from: 2
    to: 1
    label: "复制 A 到槽 0"
    detail: "A 在主机上已有就绪副本，可以直接传。"
  - from: 2
    to: 3
    label: "只为 B 发起读"
    detail: "B 在主机上缺失，负责填充的任务请求文件后端。"
  - from: 3
    to: 2
    label: "把 B 写入主机缓冲"
    detail: "文件读完后，B 还需到达设备。"
  - from: 2
    to: 1
    label: "复制 B 到槽 1"
    detail: "等这两个分片所需的完成条件都满足，使用它们的层才可以执行。"
{{< /trace >}}

这里按依赖列出事件。若后端允许并行，A 的复制和 B 的文件读取可以重叠。把 B 也留在主机后再试一次，应该消失的是两条文件路径上的消息。查找和设备复制仍然存在。

## 沿着数据找到实现

|问题|源码所有者|
|---|---|
|谁认出本地前缀之外还能复用多少 token|`UCMConnector.get_num_new_matched_tokens` 及其实际分派实现|
|谁提供本步的目标块|引擎分配后调用 `update_state_after_alloc`；connector 在 `build_connector_meta` 中把需要的信息带给 worker|
|哪些 KV 张量或状态组成一个缓存布局|Connector 的布局实现及 HMA/HLA 适配|
|保存/加载何时完成|worker 的传输与等待回调，以及相应 Store 后端|

先沿一张卡的例子查到加载完成，再看[混合布局的反例](../04-vllm-integration/05-patch-anatomy.md)。在多卡环境中，rank 表示并行组中的一个参与者。多个 rank 可以共用一份 MLA 的 KV，但各自的私有状态仍要送到对应的 rank。只检查总字节数可能漏掉一个没有收到数据的参与者。
