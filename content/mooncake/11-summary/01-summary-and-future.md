---
title: "从 v0.3.14 回看存储和传输的取舍"
weight: 1
description: "在一张时间线上比较按需读、提前预取和重新计算的等待，解释缓存命中为何未必更快。"
---

FAST ’25 提出用额外存储承接本可重算的 KV。请求省下多少时间，取决于缓存留下了多少可复用内容、读回要搬多少字节，以及模型会等多久。论文评测看服务目标下有效承载的请求容量，开源版本则可以沿具体组件检查每个环节。[论文](https://www.usenix.org/conference/fast25/presentation/qin)

## 什么时候值得读回

假设模型在第 6 ms 才能开始这条请求。如果完全重算公共部分要 8 ms，读回同样的位置却要 10 ms，按需读取会多等 2 ms。若在第 0 ms 就能发起预取，并能与前面的工作重叠，等模型可用时只剩 4 ms 的读取。下图只比较公共前缀准备完毕的时刻，所有时长都是示意。

{{< timeline >}}
title: "同一份缓存的三种代价"
unit: "毫秒"
ticks: [0, 6, 10, 14, 16]
tracks:
  - name: "重算"
    bars: [[6, 14, "计算 8"]]
  - name: "按需读"
    bars: [[6, 16, "读 10"]]
  - name: "预取"
    bars: [[0, 10, "读 10"]]
steps:
  - title: "设备可用"
    detail: "若尚未准备前缀，模型现在可以开始重算。预取路径已经复制了 6 ms。"
    at: 6
  - title: "预取完成"
    detail: "提前读回的路径只阻塞模型 4 ms，前提是确实能重叠且缓存仍有效。"
    at: 10
  - title: "重算完成"
    detail: "完整重算比按需读取早 2 ms。"
    at: 14
  - title: "按需读完成"
    detail: "在这个例子中，越早发现可用副本，越有机会重叠复制。"
    at: 16
{{< /timeline >}}

这还没计入预取占用的主机缓冲、网络竞争和误取开销。实际比较要记录同一请求的查找、读回、模型就绪与首 token 时刻。

## v0.3.14 的三个观察点

1. **谁知道缓存位置。** 引擎与 Store 发布事件，Conductor 为路由器维护多层前缀索引。路由查询结果还能结合负载等信息做最终选择。[Conductor](../02-architecture/03-conductor-scheduler.md)
2. **怎样读到数据。** Store 支持可选的 SSD 到 DRAM 预取。开启后，只有磁盘可读副本时，指定选项的存在性查询可以触发后台提升。预取尚未完成时，后续读取仍可能由 SSD 供数。[SSD 预取](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/store/ssd-prefetch.md)
3. **怎样选传输路径。** TENT 根据可达性、拓扑和负载选路。v0.3.14 更新了异步 TCP、多 rail 和大读请求分条。应分别测量传输和应用层 TTFT。[版本记录](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.14)

如果部署目标是交接同一个请求，从[直传](../08-integration/01-vllm-integration.md)开始。如果要利用不同请求之间相同的手册或系统提示，先做[跨实例 Store 复用](../10-deployment/01-deployment-guide.md)。
