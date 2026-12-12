---
title: "数据传输实现"
weight: 3
description: "从两个 64 KiB 切片的偏移、链路和完成记录，解释多网卡选择与批次进度。"
---

一笔 128 KiB 的写入，能否让两张网卡各传一半？要先确认请求是否被拆成两片、两个候选路径都可访问这段内存，以及所用算法是否会把第二片分到其他链路。传输成功也要等所需的片都完成。

## 先把地址对应起来

为了手算，假设源、目的各自只跨一个已经注册的连续区域，示例固定每片 64 KiB，不考虑其他对齐与边界限制。

| 切片 | 源偏移 | 目标偏移 | 长度 |
|---|---:|---:|---:|
| S0 | 0 | 0 | 65536 B |
| S1 | 65536 | 65536 | 65536 B |

```python
length = 128 * 1024
limit = 64 * 1024
regions = [(offset, min(limit, length - offset))
           for offset in range(0, length, limit)]
assert regions == [(0, 65536), (65536, 65536)]
assert sum(size for _, size in regions) == length
```

在[经典 RDMA transport](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp) 中，还要确认当前地址所在的注册区域、对应访问键和网卡上下文。示例只演示连续区间的覆盖关系，真实实现的分片可能受这些边界限制。

## 什么时候会换一条 rail

rail 表示这里的一条网络通路。假设源数据在 NUMA 域 0，两条可达路径每传一片花费一个时间单位，跨域代价也按一个单位估算。只选最近网卡时，拓扑不变就没有换路的理由。如果允许考虑已排队的工作，结论会改变。

{{< mechanism "mooncake-numa-rails" >}}

图中第二步假设较近链路要等三片，代价为 3 + 1，较远链路没有排队，代价为 1 + 1。这是解释[负载感知选路](/mooncake/05-tent/01-design-overview/)的教学模型，不能当作所有经典 TE 后端都会轮换网卡的保证。实测时记录分片的设备对、长度、投递时刻和完成时刻。

## 完成队列如何推进一个批次

下面假设只有一个任务，它包含 S0、S1 两片。每次成功只把对应区间计入有效字节。失败后能否重试取决于后端、错误类型和当前策略。

{{< stateboard >}}
title: "第二片重试时，第一片无需重复计数"
rows: ["S0", "S1", "有效字节", "任务"]
steps:
  - title: "已提交"
    detail: "投递成功不代表数据已经到达目标。"
    cells: [["在途"], ["在途"], ["0"], ["等待"]]
    focus: [[0, 0], [1, 0]]
  - title: "第一片完成"
    detail: "第一片已经写完，第二片仍有工作在途。"
    cells: [["成功"], ["在途"], ["65536"], ["等待"]]
    focus: [[0, 0], [2, 0]]
  - title: "第二片可重试"
    detail: "示例假设该错误符合重试条件。失败的尝试不增加有效字节。"
    cells: [["成功"], ["重试"], ["65536"], ["等待"]]
    focus: [[1, 0]]
  - title: "重试成功"
    detail: "第二片覆盖剩余区间，完成 128 KiB。若重试被终止并报错，则该任务失败。"
    cells: [["成功"], ["成功"], ["131072"], ["成功"]]
    focus: [[1, 0], [2, 0], [3, 0]]
{{< /stateboard >}}

读 [`submitPostSend`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_endpoint.cpp#L1318-L1438) 时，观察 `wr_id` 怎样关联切片。再看 [worker 的完成处理](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/worker_pool.cpp#L1117-L1220)如何区分正常、失败及待处理的工作。若出现一直等不齐的批次，用[两项一成一败的例子](/mooncake/12-code-walkthrough/04-rdma-transfer-trace/)核对完成和成功的区别。
