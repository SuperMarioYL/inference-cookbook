---
title: "Conductor 怎样为路由器查找 KV 前缀"
weight: 3
description: "用四段 64-token 区间计算各层新增覆盖，并理解实际驱逐与索引更新的时间差。"
---

假设两台推理实例都能处理下一条请求，只有其中一台保留了手册的前半段。路由器可以把 token 序列交给 Conductor，查询各实例在设备、主机和磁盘层上有多少前缀可复用，再结合队列和自己的策略选择目标。

v0.3.14 已公开 `mooncake_conductor`。它订阅 vLLM、SGLang 和 Mooncake Store Master 的增加、删除和清空事件，并把这些事件换算成一致的前缀索引。FAST ’25 论文还讨论了完整服务的调度、预测和负载控制，两者的责任边界不同。[开源设计](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/conductor-architecture-design.md) · [论文](https://www.usenix.org/conference/fast25/presentation/qin)

## 一次查询怎样比较不同层

查询上下文由 tenant、model、LoRA 和块长决定，还绑定来源采用的哈希方案。Conductor 根据 query 的 token 重算前缀哈希，然后沿连续前缀查询。某一层级第一次失配即停止该层级的累计。返回的 device、cpu_local、cpu_share、disk 是可覆盖范围逐步放宽得到的累计 token 数，不能相加。例如得到 64、128、128、192，只代表最长可覆盖 192 个 token。多个 DP rank 汇总到实例时，每一层取该实例各 rank 的最大值。[查询流程](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/conductor-architecture-design.md)

设一条请求共 256 个 token，块长为 64。下表按“允许使用的存储层”逐行放宽条件。假定布局与键一致，且没有额外的尾块重算。

| 可访问到哪一层 | 累计覆盖 | 这一层新增 |
|---|---:|---:|
| 设备 | 64 | 64 |
| 本地主存 | 128 | 64 |
| 共享主存 | 128 | 0 |
| 磁盘 | 192 | 64 |

如果允许读磁盘，这次最多能覆盖三块，剩下 64 个位置需要计算。如果只允许到本地主存，则剩 128 个位置。是否值得为了多复用 64 个位置去读磁盘，取决于等待与重算的实际成本。

## 事件如何改变读到的结果

{{< stateboard >}}
title: "路由器何时能查到块 B"
rows: ["时刻", "设备", "索引", "本次查询"]
steps:
  - title: "创建尚未发布"
    detail: "假设只看实例 A 的第一块 B，设备上已有数据，查询时索引尚无它的记录。"
    cells: [["创建"], ["有 B"], ["无 B"], ["查空"]]
    focus: [[1, 0], [3, 0]]
  - title: "接收创建事件"
    detail: "BlockStored 更新了索引，此刻还没有新的查询。"
    cells: [["更新"], ["有 B"], ["有 B"], ["未查询"]]
    focus: [[2, 0]]
  - title: "驱逐后查询"
    detail: "A 已经移除该块，删除消息仍在途中。此时发起的查询可能高估覆盖。"
    cells: [["驱逐"], ["无 B"], ["有 B"], ["命中 A"]]
    focus: [[1, 0], [2, 0], [3, 0]]
  - title: "删除事件到达"
    detail: "如果没有其他持有者，再次查 B 就会得到空结果。"
    cells: [["更新"], ["无 B"], ["无 B"], ["查空"]]
    focus: [[2, 0], [3, 0]]
{{< /stateboard >}}

## 为什么同样的 token 仍可能查不到

查询、发布端要使用相同的模型、租户、LoRA、块尺寸和哈希方案。缓存被驱逐时对应记录会删除。事件序号发生跳跃时，能否补齐取决于发布端是否提供重放。路由器根据索引选择实例，持有目标块的引擎再发起读取。[事件订阅与查询](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/subscriber-guide.md)

## 事件缺口会怎样影响路由

引擎发布端可以配置 replay endpoint。Conductor 发现序号跳跃时，暂存新事件并请求缺失范围，按顺序恢复。Mooncake Store Master 没有这条 replay 接口。无法恢复时，索引清掉来自该来源的记录并标记 stale，直到重新注册。此时返回命中减少，可能是路由可见性变化，而实际 Store 中的字节仍然存在。

## 论文里的调度目标怎样映射到开源组件

论文同时关注 TTFT、逐 token 延迟和符合 SLO 的容量。开源查询给路由端提供的是缓存局部性。假设有两个候选实例。A 在设备上多命中一个块但队列很长，B 要多做一次 prefill 却能立即服务。选择哪个实例要看路由器的排队、计算和传输估计。Conductor 没有向查询者承诺某个固定权重公式或必达的 SLO。[FAST ’25 调度与实验](https://www.usenix.org/conference/fast25/presentation/qin)
