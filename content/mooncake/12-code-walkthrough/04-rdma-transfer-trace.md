---
title: "一批 RDMA 读取何时结束"
weight: 4
description: "从远端读取的实际字节回程到完成记录，区分工作失败、轮询故障与可用数据。"
---

一批 RDMA Read 收到两个完成事件，其中一个失败，应当停止等待还是继续？假设本批只提交了两个工作请求，都要求完成通知，并且独占这个完成队列（CQ）。两项都已经结束，只有成功的那项能交给读取者。若先丢掉失败事件再等到两个成功，第二个成功可能永远不会来。

## 一次读取的准备和回程

{{< trace >}}
title: "从远端源区域读到本地目标"
actors: ["读进程", "本地网卡", "远端网卡", "持有进程"]
steps:
  - from: 3
    to: 0
    label: "交换远端描述"
    detail: "通过控制通道取得可读范围、长度和访问键，持有进程在访问期间保留该内存。"
  - from: 0
    to: 1
    label: "投递读取"
    detail: "描述本地目标、远端源、长度及工作请求 ID。成功投递时还不能使用目标数据。"
  - from: 1
    to: 2
    label: "读取指定范围"
    detail: "网卡沿已建立的队列对发送请求。"
  - from: 2
    to: 1
    label: "数据返回"
    detail: "远端网卡从已注册源区读取数据并返回，本地网卡写入目标缓冲。"
  - from: 1
    to: 0
    label: "检查完成记录"
    detail: "读进程从 CQ 取得完成记录，核对工作请求 ID 和成功状态。"
{{< /trace >}}

这是普通单边读取的方向。前两篇 vLLM 直传示例中，D 提供目标位置，P 主动写入，方向与这里的 Read 不同。两种操作都需要约定源和目标范围，且数据可用性不能只看控制消息。

## 在 v0.3.14 中找到对应代码

| 观察点 | 要核对的事实 |
|---|---|
| [设备上下文](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_context.cpp) | 注册的内存区域是否覆盖本次范围，选定设备与访问键是否匹配 |
| [提交工作请求](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_endpoint.cpp#L1318-L1438) | `wr_id` 如何关联切片，是否请求逐项通知，链式提交是否全部成功 |
| [处理完成记录](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/worker_pool.cpp#L1117-L1220) | 完成状态、已完成前缀、失败与重试如何推进任务 |

读 `ibv_post_send` 时要先分清本地 scatter/gather 项与远端地址。对 Read，本地项描述目标及 lkey，工作请求中的 `remote_addr` 和 rkey 描述源。批量提交失败时要通过 `bad_wr` 区分已经投递的前缀和未接受的工作，不能假设整条链都没发出。

## 在 CPU 上复现一个成功和一个失败

下面把 CQ 返回值写成教学输入。`poll()` 返回这一轮取出的记录列表，空列表表示暂时没有，轮询本身失败则抛出异常。假设所有工作都已成功投递，ID 唯一，且每项都有且只有一条完成通知。它演示如何结算状态，不涉及真实网络、重试或超时。

```python
def collect_completions(submitted, poll):
    pending = set(submitted)
    outcomes = {}
    while pending:
        for wr_id, status in poll():
            if wr_id not in pending:
                raise ValueError(f"unexpected completion {wr_id}")
            pending.remove(wr_id)
            outcomes[wr_id] = status
    return outcomes

polls = iter([[], [(42, "REMOTE_ACCESS_ERROR")], [(41, "SUCCESS")]])
results = collect_completions([41, 42], lambda: next(polls))
assert results == {41: "SUCCESS", 42: "REMOTE_ACCESS_ERROR"}
assert not all(status == "SUCCESS" for status in results.values())
```

{{< stateboard >}}
title: "完成两项，成功一项"
rows: ["工作请求", "状态", "仍在等待", "可读"]
steps:
  - title: "两项在途"
    detail: "两个目标都不能消费。"
    cells: [["41", "42"], ["在途", "在途"], ["是", "是"], ["否", "否"]]
    focus: [[1, 0], [1, 1]]
  - title: "42 先报错"
    detail: "失败也是终态，移出等待集合，保留错误码。"
    cells: [["41", "42"], ["在途", "访问错误"], ["是", "否"], ["否", "否"]]
    focus: [[1, 1], [2, 1]]
  - title: "41 成功"
    detail: "等待集合已经清空。上层若要求两个区间都有效，这个批次仍须报告失败。"
    cells: [["41", "42"], ["成功", "访问错误"], ["否", "否"], ["是", "否"]]
    focus: [[1, 0], [3, 0]]
{{< /stateboard >}}

实际的 `ibv_poll_cq` 返回负值表明轮询本身出错，应离开普通等待逻辑并交由上层处理。此时还没拿到的完成结果不能伪造成成功，相关缓冲能否释放也要另行确认。若采用合并通知、共用 CQ 或重试，计数规则会改变，应按上述 worker 代码把完成记录映射回切片和任务。

## 如何定位传输慢

在 Linux RDMA 主机用 `ibv_devices` 查看设备，用 `ibv_devinfo -d mlx5_0` 查看端口状态，实际设备名以本机为准。若提交后没有有效进展，分别检查双方的连接、注册范围、完成状态和重试记录。最好将任务 ID 与设备、方向、长度一起保存，让每一步都能对应到本次请求。

固定网卡型号、链路、NUMA、消息大小、并发和方向。用小消息看延迟，用足够多的在途字节观察能否填满链路，分别记录提交时刻和 CQ 完成时刻。把网络线速换成应用可见的字节速率还要考虑协议开销。两者也都不能直接换算为模型的首 token 延迟。[本版 TE benchmark 与测试参数](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/performance/mooncake/tebench.md)

批量投递是否获益，要在相同消息大小和总负载下比较逐项等待与多项在途。将提交耗时、等待耗时、有效字节数和失败数分开记录，再读[测量口径](/mooncake/09-performance/01-benchmarking/)和[多网卡路径](/mooncake/04-transfer-engine/03-data-transfer-impl/)。
