---
title: "Transfer Engine 架构"
weight: 1
description: "用两项任务和三片数据解释 C++ Transfer Engine 的注册、提交、完成查询与释放。"
---

Transfer Engine（TE）承担一次明确的数据移动。以两个写任务为例，应用需要交出源地址、目的位置和长度，保留这些缓冲直到访问结束，再决定何时允许接收者使用。Store 按对象名查副本、模型按前缀复用等决策在 TE 的调用方完成。

## 从接口看一笔写入

以下按[经典 C++ API](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/api-reference/cpp/transfer-engine.md)整理。先注册本地缓冲，打开对端 segment，申请能容纳两个任务的批次。每次调用都要检查自身返回值。

| 操作 | 取得什么 | 有效期与限制 |
|---|---|---|
| `registerLocalMemory` | 可由所选传输访问的本地范围 | 使用期间不能移动或释放底层存储 |
| `openSegment` | 目标段句柄 | 内存段的 target_offset 对应对端地址，文件段按文件偏移解释 |
| `allocateBatchID(2)` | 可提交两个任务的批次 ID | 拿到 ID 时还没搬任何字节 |
| `submitTransfer` | 提交调用的 Status | OK 代表接受，还要观察完成 |
| `getTransferStatus` | 某个任务的 TransferStatus | 同时检查查询本身是否 OK 和任务状态 |
| `freeBatchID` | 回收批次资源 | 仍有待完成请求时会拒绝回收，释放后不能再用旧 ID 查询 |

一项 `TransferRequest` 列出 `source`、`target_id`、`target_offset`、`length` 与操作方向。`source` 始终是发起端的本地缓冲。WRITE 从本地取数，READ 则把远端内容写回这个本地范围。不能只凭字段名推断方向。

## 任务、批次、切片

假设 batch 7 包含任务 0 和 1，长度分别为 128 和 64 KiB。下面按 64 KiB 切片。图示是任务进度的概念账本，具体接口可能不暴露逐片进度。

{{< stateboard >}}
title: "最后一片属于哪个任务"
rows: ["任务 0", "任务 1", "成功任务", "批次"]
steps:
  - title: "两项已提交"
    detail: "任务 0 有两片，任务 1 只有一片。"
    cells: [["0／2"], ["0／1"], ["0／2"], ["等待"]]
    focus: [[0, 0], [1, 0]]
  - title: "短任务先结束"
    detail: "任务 1 的唯一切片完成，任务 0 还没有完成。"
    cells: [["0／2"], ["1／1"], ["1／2"], ["等待"]]
    focus: [[1, 0], [2, 0]]
  - title: "长任务完成一半"
    detail: "已经有两片成功，但仍只有一项任务全部完成。"
    cells: [["1／2"], ["1／1"], ["1／2"], ["等待"]]
    focus: [[0, 0], [2, 0]]
  - title: "最后一片成功"
    detail: "全部三片成功，本例中两项任务都已成功。应用现在可以检查聚合结果。"
    cells: [["2／2"], ["1／1"], ["2／2"], ["成功"]]
    focus: [[0, 0], [2, 0], [3, 0]]
{{< /stateboard >}}

若有切片重试，失败的尝试不能重复算入成功字节。若重试后仍失败，任务会进入失败结果，批次也不能当作完整内容使用。特别是 [RDMA 批次的快速查询](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/api-reference/cpp/transfer-engine.md#transferenginegetbatchtransferstatus) 在 WAITING 时可能只报告已传字节下界 0。读到 0 不能直接认定网卡没有工作。

## 从哪条代码路径继续

[`TransferEngine` 构造函数](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transfer_engine.cpp#L534-L543)在支持选择的构建中检查 `MC_USE_TENT` 和 `MC_USE_TEV1`。[开关解析](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transfer_engine.cpp#L28-L33)将未设置或值为 `0`、`false`、`off`、`no` 视作关闭。确认实际构建及两个变量后，再选择[经典 RDMA 的切片与完成](/mooncake/04-transfer-engine/03-data-transfer-impl/)或 [TENT 的后端选择](/mooncake/05-tent/03-transport-backends/)。

某些内部路径会复用切片描述符。描述符记录本次地址、长度与状态，它的缓存寿命和用户字节的有效期是两件事。调用者要按任务完成和上层协议回收缓冲，随后关闭不再使用的段并解除注册。可对照[两个 Python 进程传 13 字节](/mooncake/08-integration/03-python-api-overview/)观察这一边界。
