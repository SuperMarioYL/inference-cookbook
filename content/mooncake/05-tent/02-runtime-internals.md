---
title: "TENT 运行时内部机制"
weight: 2
description: "沿一个包含本地和跨机操作的批次，理解 TENT 选后端、暂存中转和完成清理。"
---

调用者提交同一批中的两项请求。任务 A 从本机一段主存读到另一段主存，任务 B 跨机写入远端。即使 A 很快完成，B 仍可能等待目标设备。TENT 需要把底层不同操作的结果对应回原任务。

## 批次如何拆开

[`TransferEngineImpl`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/tent/src/runtime/transfer_engine_impl.cpp)负责批次、提交和状态查询。`resolveTransport` 结合源和目标描述找出可用路径。运行时可将同一后端的工作组织到子批次，跟踪不同通路各自的进展。

{{< trace >}}
title: "一个 TENT batch 怎样分给多个后端"
actors: ["调用者", "运行时", "本地通路", "网络通路"]
steps:
  - from: 0
    to: 1
    label: "提交 A、B"
    detail: "假设策略为两项各选出不同的后端。调用方仍保留同一个批次 ID。"
  - from: 1
    to: 2
    label: "A 本地复制"
    detail: "两端内存满足本地访问条件。"
  - from: 1
    to: 3
    label: "B 跨机写入"
    detail: "此项需要访问另一台机器的目标，可能还要分片。"
  - from: 2
    to: 1
    label: "A 完成"
    detail: "只更新 A 的结果。网络任务还没完成，整批仍不能按成功使用。"
  - from: 3
    to: 1
    label: "B 完成"
    detail: "所有必需的目标都已确认。若 B 失败，应报告哪一项失败。"
  - from: 1
    to: 0
    label: "返回查询结果"
    detail: "观察任务状态时仍使用原来的任务顺序。"
{{< /trace >}}

## 没有直连时，哪块内存不能回收

假设 B 的源设备没有可直接抵达目标的路径，但存在可用的主机暂存区与后续通路。把 B 先搬到主存，再从主存搬到目的端。两段都依赖同一个中转范围。

{{< stateboard >}}
title: "中转区从分配到释放"
rows: ["第一段", "第二段", "中转区", "目标"]
steps:
  - title: "保留暂存区"
    detail: "先准备能让两段操作都访问的主存。"
    cells: [["未开始"], ["未开始"], ["已保留"], ["不可读"]]
    focus: [[2, 0]]
  - title: "写入主存"
    detail: "第一段正在写入，下一段不能读取尚未填完的范围。"
    cells: [["写入中"], ["等待"], ["被写入"], ["不可读"]]
    focus: [[0, 0], [2, 0]]
  - title: "向目标搬运"
    detail: "中转区现在由第二段读取，即使第一段成功也不能提前回收。"
    cells: [["成功"], ["传输中"], ["被读取"], ["不可读"]]
    focus: [[1, 0], [2, 0]]
  - title: "两段都结束"
    detail: "假设两段都成功且没有遗留访问，可以解除这次暂存区占用。"
    cells: [["成功"], ["成功"], ["可归还"], ["可交付"]]
    focus: [[2, 0], [3, 0]]
{{< /stateboard >}}

[`ProxyManager` 的清理流程](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/tent/src/runtime/proxy_manager.cpp#L40-L211)会跟踪仍未排空的操作。若调用者先看到超时，不能由此认定后台已经停止访问缓冲。读异常分支时逐项核对本地与远端仍固定的缓冲区，以及哪一个完成条件允许清理。

## 源码阅读顺序

先从 [`allocateBatch` 和 `freeBatch`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/tent/src/runtime/transfer_engine_impl.cpp#L1173-L1230) 看批次寿命，再跟 [`resolveTransport`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/tent/src/runtime/transfer_engine_impl.cpp#L2244-L2290)和[提交入口](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/tent/src/runtime/transfer_engine_impl.cpp#L2979-L3046)。如果 B 走 RDMA，再沿[后端的工作线程](/mooncake/05-tent/03-transport-backends/)追到切片完成。
