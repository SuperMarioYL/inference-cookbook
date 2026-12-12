---
title: "TENT 怎样选择传输路径"
weight: 1
description: "按两条链路的在途量与估计带宽手算单片选路，并区分提交失败与运行中故障。"
---

一台主机可能有多张网卡，本地 GPU 也可能通过不同链路连接。TENT（Transfer Engine NEXT）接收源位置、目标位置和数据长度，再从当前拓扑与可用 transport 中选择路径。调用方追踪传输状态，路径选择由运行时承担。[TENT 设计](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/tent/overview.md)

## 从请求到切片

较大的数据请求可以拆成多个 slice。合适的多 rail 配置允许它们分布到不同链路。可达性、负载与链路状态会影响选择。路径退化后，后续请求可能采取不同路由。`v0.3.14` 增加异步 TCP、多 rail 路由及大读请求分条等能力。是否实际启用某条路径，要看构建的后端、GPU/NIC 拓扑和运行配置。[传输选择](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/tent/transport-selector.md) · [版本说明](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.14)

看性能时，记录单条传输的大小、各 rail 实际分到的字节和尾延迟。把每条链路最后一个 slice 的完成时刻对齐，可以看出尾延迟集中在哪张网卡。[TENT 指标](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/tent/metrics.md)

## 直连不可用时，数据经过哪里

应用程序向 TENT 提交源地址、目标段、偏移量与长度。运行时再根据配置和当前条件选择后端。

1. 确定源和目的地之间有哪些传输后端和路径可用
2. 在运行时选择执行计划
3. 如果条件变化，可以为后续请求变更决策

若直接路径不可用但存在可行的中转通路，TENT 可以安排分级传输（staged transfer），例如经过主机内存。中转缓冲何时能释放，参见[一次两段复制](/mooncake/05-tent/02-runtime-internals/)。

比较 GPU 直连与主存中转时，记录源/目标 segment、内存位置和实际选中的路径。传输字节量相同，中转仍会额外占用 Host 带宽。

## 多 rail 的两种选择

在 RDMA 切片分配中，基础模式先选最近的非空 NUMA 层级，再在该层轮换网卡。智能模式用在途字节、切片大小和指数加权移动平均（EWMA）带宽估算完成时间，再乘以 NUMA 权重。这样，最近的网卡已经拥堵时，更远的可达路径也可能更早完成。应从实际配置确认采用哪个模式。[Slice spraying 设计与参数](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/tent/slice-spraying.md)

### 用一片数据比较两个候选

假设本片 64 KiB。两张网卡的带宽估计都为每毫秒 64 KiB，近端 NUMA 权重 1，远端权重 2。按上游单片示意，分值为 `(在途字节 + 本片字节) ÷ 估计带宽 × NUMA 权重`。以下数字仅用于演算，权重加成代表选路代价，不是链路又传了一次数据。

{{< timeline >}}
title: "近端有三片在途时的估算"
unit: "分值"
ticks: [0, 1, 2, 3, 4]
tracks:
  - name: "近端"
    bars: [[0, 3, "在途 3"], [3, 4, "本片"]]
  - name: "远端"
    bars: [[0, 1, "本片"], [1, 2, "加权"]]
steps:
  - title: "先看远端"
    detail: "远端当前没有排队，基础时间 1 ms。"
    at: 1
  - title: "计入权重"
    detail: "乘以远端的权重 2 后，候选分值为 2。"
    at: 2
  - title: "比较近端"
    detail: "近端要处理四片，权重 1，分值为 4。本例中远端胜出。"
    at: 4
{{< /timeline >}}

在途片清空后，近端分值回到 1。智能选择还会根据后续完成信息更新带宽估计。若同一批有多个切片，分配还会受到权重分布等机制影响，不能简单把所有切片都交给单片分值最低的候选。[同一拓扑下的两次选择](/mooncake/04-transfer-engine/03-data-transfer-impl/)

## 失败发生在提交还是完成队列

某条 rail 的失败完成记录 可以触发故障计数和冷却。试探成功后路径重新参与调度。另一层机制允许一项已提交的任务在符合条件时改走其他 transport。提交阶段直接返回非 OK 时，该任务进入失败状态。对照提交返回值和后续 completion，可找到出错阶段。[故障恢复与限制](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/tent/failover.md)
