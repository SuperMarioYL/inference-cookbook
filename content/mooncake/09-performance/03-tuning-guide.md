---
title: "性能调优指南"
weight: 3
description: "从一次传输的排队与完成时间出发，对照 v0.3.14 的经典 TE 参数和 TENT 选路。"
---

如果 128 KiB 的写入偶尔很慢，先找出时间花在准备连接、等待提交，还是等最后一片完成。相同的延迟曲线可能来自不同原因。本文以 v0.3.14 为基线，先核对正在使用的引擎和生效配置，再改变一个变量。

## 从可重复的对照开始

固定主机、网卡、内存介质、方向、消息总量、并发和线程绑定。用[基准工具](/mooncake/09-performance/01-benchmarking/)分别保存预热后的有效带宽、P50 与 P99、CPU 占用及失败数。首轮建立连接和注册的耗时单列。只要错误或超时增加，就要先检查结果完整性，不能只比较成功样本。

以固定的 1 MiB 请求为例，假设不跨注册区，忽略额外分片限制。分片越细，同样的字节可能产生更多提交工作，也可能有更多机会分散到不同链路。

{{< stateboard >}}
title: "改变分片大小，不改变有效载荷"
rows: ["请求大小", "分片上限", "切片数", "检查重点"]
steps:
  - title: "细分片"
    detail: "1 MiB 除以 16 KiB 等于 64 片。观察每片调度成本和 CPU 占用。"
    cells: [["1 MiB"], ["16 KiB"], ["64"], ["提交开销"]]
    focus: [[1, 0], [2, 0]]
  - title: "较大分片"
    detail: "1 MiB 除以 64 KiB 等于 16 片。比较尾部等待是否集中在少数链路。"
    cells: [["1 MiB"], ["64 KiB"], ["16"], ["尾部等待"]]
    focus: [[1, 0], [2, 0], [3, 0]]
  - title: "继续加大"
    detail: "256 KiB 只剩四片。如果要分配给八张网卡，这一请求已无法让每张都得到一片。"
    cells: [["1 MiB"], ["256 KiB"], ["4"], ["可用并行度"]]
    focus: [[2, 0], [3, 0]]
{{< /stateboard >}}

这是工作量计算，不是实测性能排名。在相同负载下重复采样。若减小切片后 CPU 耗尽而有效带宽没有提高，回到原值并检查工作线程分布。若放大后只有一张网卡忙，查每张卡分到多少字节和最后完成时刻。

## 经典 TE 的配置起点

下表来自[配置字段](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/include/config.h#L45-L80)和[环境变量解析](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/config.cpp)。它们是该版本的配置初值，不是不同平台的最优值。运行时还要检查设备限制和实际加载路径。

| 环境变量 | 配置初值 | 先看哪个现象 |
|---|---:|---|
| `MC_GID_INDEX` | -1 | 自动选择的 GID 是否适合当前网络 |
| `MC_SLICE_SIZE` | 65536 B | 分片数量和工作线程开销 |
| `MC_WORKERS_PER_CTX` | 2 | 每个上下文的轮询与提交是否跟得上 |
| `MC_NUM_CQ_PER_CTX` | 1 | 完成队列是否积压 |
| `MC_NUM_QP_PER_EP` | 2 | 端点上的并行提交是否被队列限制 |
| `MC_MAX_WR` | 256 | 请求深度和设备实际可用深度 |
| `MC_RETRY_CNT` | 9 | 是瞬时错误，还是同一不可达路径反复重试 |
| `MC_IB_PCI_RELAXED_ORDERING` | 1 | 设备和运行库能否使用相应的注册能力 |

### 如何核对 Relaxed Ordering

[字段初值](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/include/config.h#L222-L223)为 1。[环境变量解析](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/config.cpp#L827-L836)可覆盖配置。0 表示关闭，1 表示在支持时启用，2 表示自动，在 [v0.3.14 的经典 RDMA 路径](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp#L155-L163)中与 1 的处理相同。再检查[注册能力探测](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp#L256-L276)与实际注册结果。显式设为 1 与保持这一默认设置不能构成开关对照。

若需要在测试环境比较，分别使用关闭和支持时启用两次独立进程，保持驱动、设备、内存和并发不变。先检查读回内容与上层同步契约，再比较有效带宽。不同硬件和访问模式下没有固定的收益百分比。

## TENT 中先看选路和在途工作

TENT 的配置及反馈路径与经典 TE 分开。以 RDMA 的[切片选择器](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/tent/slice-spraying.md)为例，基础模式从最近的非空拓扑层级取候选，智能模式还参考在途字节和历史带宽。记录每条 rail 的在途量与最后响应时刻，防止只看总带宽而遗漏慢链路。

| 现象 | 先取得的证据 | 可独立比较的一项变化 |
|---|---|---|
| 单路饱和，其他网卡空闲 | 注册范围、候选设备、每条路径字节数 | 在两条路径都可用时比较选择策略 |
| 小消息 P99 偏高 | 等待队列、线程利用率与本地或跨 NUMA 访问 | 固定缓冲位置，只改变工作线程所在域 |
| 首批慢，后续正常 | 初始化、内存注册、建连和首批投递时刻 | 把预热与正式统计分开 |
| 大批次吞吐变高但单条请求更慢 | 凑批等待和提交后的完成延迟 | 固定有效消息总量，只改变每批项数 |
| 端到端首字仍慢 | 两池排队、实际外部命中和读回等待 | 对照冷、热前缀，保持路由与模型一致 |

同一变化如果降低了测试工具的平均延迟却提高了业务关心的 P99，应按原先的服务目标决定是否保留。需要追到实际投递和完成记录时，参见[调试步骤](/mooncake/04-transfer-engine/05-code-debug-traces/)。
