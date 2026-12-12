---
title: "Transfer Engine 代码调试追踪"
weight: 5
description: "调试经典 Transfer Engine 的拓扑、内存注册与 RDMA Write，用同一批任务核对完成状态。"
---

调试一次 128 KiB 的 RDMA Write，可以先把四样信息写在同一行。它们是批次与任务号、源和目的区间、两端网卡、最终状态。下面按这些信息的产生顺序，从硬件发现追到完成通知。使用的是 Mooncake v0.3.14 **经典 Transfer Engine**，TENT 的后端选择见[另一条链路](/mooncake/05-tent/01-design-overview/)。

## 调试环境准备

在 Linux 上按[编译指南](/mooncake/00-beginner-guide/04-build-and-development/)准备与当前进程一致的源码、库和调试符号。在源码根目录查符号，先确认运行的路径。若已装的 Python wheel 与本次构建无关，在刚编出的原生库上设置断点不会命中。

```bash
cd mooncake-transfer-engine
rg -n 'Topology::(discover|resolve|selectDevice)' src/topology.cpp
rg -n 'registerLocalMemory|submitTransfer|submitPostSend' src/transport/rdma_transport
rg -n 'wr_id|IBV_WC_SUCCESS|markSuccess|markFailed' src/transport/rdma_transport/worker_pool.cpp
```

### Transfer Engine 特有环境变量

先查看**进程启动时**的设置，再查默认值与设备协商结果。`MC_IB_PCI_RELAXED_ORDERING` 的[配置初始值是 1](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/include/config.h#L222-L223)，含义是受支持时启用。设置 0 可禁用，2 为自动模式，该版本[按与 1 相同的方式处理](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp#L155-L163)。还需要看库能力检测、MR 注册是否成功。调优篇给出[其他默认值与验证方式](/mooncake/09-performance/03-tuning-guide/)。

## 先找候选网卡

`Topology::discover` 收集设备信息。对 CPU 缓冲区检查 NUMA 归属，对 GPU 缓冲区还要看 PCI 设备位置。`resolve` 将设备信息整理为后续可查的表示。下表示范如何记录现场，编号是假设。

| 源缓冲 | 候选网卡 | 关系 | 还要检查 |
|---|---|---|---|
| CPU 域 0 | NIC A，域 0 | 本地 | 是否有该内存段的注册信息 |
| CPU 域 0 | NIC B，域 1 | 跨域 | 本次策略是否会使用该候选 |
| GPU 0 | NIC A 或 B | 取决于拓扑 | 设备内存能否由对应网卡访问 |

候选表描述可能的路径，不能证明流量真的经过哪张网卡。对照[拓扑枚举](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/topology.cpp#L824-L859)和[运行时选择](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/topology.cpp#L944-L1038)，在实际切片投递时再记下网卡。

## 两张网卡注册同一段内存

{{< trace >}}
title: "同一个范围，分别取得两套访问键"
actors: ["应用", "后端", "设备 A", "设备 B"]
steps:
  - from: 0
    to: 1
    label: "注册 128 KiB"
    detail: "示例中的两张网卡都可能被选中，地址范围相同。"
  - from: 1
    to: 2
    label: "注册到 A"
    detail: "A 的设备上下文建立 MR。"
  - from: 2
    to: 1
    label: "返回键组 A"
    detail: "记录与 A 对应的 lkey 和 rkey。"
  - from: 1
    to: 3
    label: "注册到 B"
    detail: "这里按顺序展示，实际也可能并行注册。"
  - from: 3
    to: 1
    label: "返回键组 B"
    detail: "用设备 B 时查询对应的键，不能仅凭地址相同拿 A 的注册结果。"
  - from: 1
    to: 0
    label: "登记描述完成"
    detail: "还需让对端取得相应远端区域的描述，才具备发起访问的条件。"
{{< /trace >}}

检查 [RDMA transport](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp) 的内存注册分支时，先看是否命中了已经注册的范围，再查是否走了并行注册。大块主机内存还可能涉及预触页，这会改变初始化时间，应和正式传输耗时分开记。

## 把批次号追到一次写入

{{< trace >}}
title: "应用提交后，谁在等完成"
actors: ["调用者", "引擎", "工作线程", "网卡"]
steps:
  - from: 0
    to: 1
    label: "提交批次 7"
    detail: "假设任务 0 要写 128 KiB，每片 64 KiB。"
  - from: 1
    to: 2
    label: "分派两片"
    detail: "保存任务号、两个偏移和对应网卡。"
  - from: 2
    to: 3
    label: "投递工作"
    detail: "检查本地键、远端键、目标地址与长度。"
  - from: 3
    to: 2
    label: "返回完成记录"
    detail: "实际通知策略可能合并多个工作。按记录和相关状态找回切片。"
  - from: 2
    to: 1
    label: "更新任务状态"
    detail: "区分完成、失败和等待重试。终止失败也必须结束等待。"
  - from: 0
    to: 1
    label: "查询任务 0"
    detail: "调用者以 batch ID 和任务号查询，提交成功只说明已经接受。"
  - from: 1
    to: 0
    label: "返回结果"
    detail: "确认所需任务均成功后，再按上层协议允许目标消费和源端复用。"
{{< /trace >}}

在载入对应动态库的 GDB 会话里可用以下入口。多线程断点会改变时序，先用单个小批次确认路径，再用低干扰的记录测耗时。

```gdb
set breakpoint pending on
break mooncake::Topology::discover
break mooncake::RdmaTransport::submitTransfer
break mooncake::RdmaEndPoint::submitPostSend
info breakpoints
```

停下后用 `bt`、`info args` 核对调用者和参数。若构建选择了受限提交分支，再检查 [`submitPostSendLimited`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_endpoint.cpp#L1318-L1438)。若投递成功却一直等不到结果，从[完成队列的状态处理](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/worker_pool.cpp#L1117-L1220)回查错误、重试和计数，再用[两项一成一败](/mooncake/12-code-walkthrough/04-rdma-transfer-trace/)对照。
