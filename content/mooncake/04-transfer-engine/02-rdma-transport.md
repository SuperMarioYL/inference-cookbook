---
title: "RDMA Transport 实现"
weight: 2
description: "按内存范围和网卡上下文理解注册、访问键、预触页及 Relaxed Ordering。"
---

同一段主机内存能被两张网卡访问吗？答案取决于它是否在两套设备上下文中都完成了注册。仅知道指针和长度，不能推导另一端已取得可用的访问描述。

## 从一个范围开始

假设应用分配一段 128 KiB 的主机内存，后续可能从网卡 A 或 B 发起传输。内存区域（MR）描述可访问的范围和权限。lkey 用于本地范围，远端操作还要有对应的远端描述与 rkey。

{{< trace >}}
title: "预触页与内存注册的先后关系"
actors: ["注册线程", "主机页面", "设备上下文", "元数据"]
steps:
  - from: 0
    to: 1
    label: "可选预触页"
    detail: "适用的主机内存路径可先访问页面，减少首次建立物理映射的影响。设备显存不照搬这一步。"
  - from: 0
    to: 2
    label: "分别注册范围"
    detail: "示例在 A、B 两个上下文中分别为同一范围注册。"
  - from: 2
    to: 0
    label: "返回访问键"
    detail: "把键与对应设备保存起来。不要假定两张卡的键可以互换。"
  - from: 0
    to: 3
    label: "发布可访问范围"
    detail: "按注册参数决定是否向对端提供远程访问以及何时更新描述。"
  - from: 3
    to: 0
    label: "后续按设备查键"
    detail: "实际投递还要检查切片的完整范围是否落在本次注册内。"
{{< /trace >}}

在 [v0.3.14 的 RDMA transport](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp) 中查 `registerLocalMemory` 和 `preTouchMemory`，再看 [RdmaContext](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transport/rdma_transport/rdma_context.cpp) 中的 MR 注册。首次传输很慢时，把这些步骤与工作真正投递到网卡所用时间分开。

## 地址在范围里，整个切片就有效吗

若登记区间从地址 B 开始，长度 128 KiB，起点为 B + 96 KiB 的切片最多还能覆盖 32 KiB。若一次请求还要读 64 KiB，需要核实是否有下一段注册范围及对应的键。仅比较起始地址可能漏掉越界。实际切片见[任务的地址覆盖](/mooncake/04-transfer-engine/03-data-transfer-impl/)。

## Relaxed Ordering 改变的是什么

经典 TE 的 `MC_IB_PCI_RELAXED_ORDERING` 在这个版本默认配置为 1，即在支持时申请该能力。注册时还要看运行库和设备支持。[配置来源和检测](/mooncake/09-performance/03-tuning-guide/)

放宽写入顺序允许设备的写入可见性不再简单跟随提交顺序。它不保证多笔写一定同时完成，也不表示先看见最后一笔数据就能使用整个区域。上层仍需确认所需操作的完成状态，并满足相应设备的同步要求。检查实际结果可以从[同一笔 RDMA Write 的断点](/mooncake/04-transfer-engine/05-code-debug-traces/)开始。
