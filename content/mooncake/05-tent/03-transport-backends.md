---
title: "TENT 传输后端"
weight: 3
description: "用一条策略规则和一个 RDMA 切片说明 TENT 如何决定候选、提交与结算。"
---

同一台服务器能看到两块 GPU 和两张网卡，仍不能断定一次复制会使用哪条路径。对 TENT 而言，目标段类型、两端介质、拓扑和本次请求匹配的策略共同决定候选。选出后端以后，具体设备还可能由后端继续分配。

## 先把候选列表缩小

| 请求条件 | 例子 | 需要核实的限制 |
|---|---|---|
| 同机主存 | 共享内存 | 进程间能否访问映射范围 |
| 同机 GPU | 设备间复制、进程间映射 | 两端设备的实际可达性 |
| 跨机主存 | RDMA、TCP | 允许的 transport，设备掩码，端点和已注册范围 |
| GPU 访问文件 | GDS 或可用的中转路径 | 文件服务位置和设备能力 |
| NPU 内存 | 具体平台的设备后端 | 实际启用的设备运行库和对应内存类型 |

[TENT 策略](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/tent/transport-selector.md)可按 `segment_type`、请求意图、优先级等条件匹配。以下是解释筛选的 JSON 片段，假定两端主存均支持对应传输。

```json
{
  "policy": [
    {"name": "bulk", "segment_type": "memory",
     "priority": "low", "transports": ["rdma", "tcp"]}
  ]
}
```

低优先级的内存请求命中这条规则时，按列表考虑 RDMA 和 TCP。非空 `transports` 列表会替代缓冲自身登记的候选顺序。若只写 `rdma`，不能假定还会自动把未列出的 TCP 当作同一规则的备选。另一个高优先级请求则不会因为端点相同就匹配这条低优先级规则。

[默认策略](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/tent/src/runtime/transport_selector.cpp#L84-L139)对文件和内存分别初始化。内存的空列表沿用缓冲提供的顺序，所以不能将一张固定的全局优先级表套在所有机器上。

## 走进 RDMA 的工作线程

{{< trace >}}
title: "从一片数据追到完成记录"
actors: ["提交方", "线程", "设备选择", "端点与 CQ"]
steps:
  - from: 0
    to: 1
    label: "切片入队"
    detail: "保留原任务和切片范围，本片还没有被投递到设备。"
  - from: 1
    to: 2
    label: "申请候选设备"
    detail: "考虑拓扑、请求策略和设备使用情况。"
  - from: 2
    to: 1
    label: "确定设备对"
    detail: "选定设备后要使用相应的地址范围与访问键。"
  - from: 1
    to: 3
    label: "投递切片"
    detail: "工作线程取得可用端点并提交工作。"
  - from: 3
    to: 1
    label: "处理完成记录"
    detail: "根据结果推进成功、可重试或失败分支，不能只计记录数量。"
  - from: 1
    to: 2
    label: "结算资源"
    detail: "跟踪本次在途量与配额释放。重试时还需为下一次尝试选择可行路径。"
  - from: 1
    to: 0
    label: "汇总任务状态"
    detail: "本片结束后，检查原任务是否还有其他未完成的片。"
{{< /trace >}}

读 [Workers 的实现](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/tent/src/transport/rdma/workers.cpp)时，可查 `allocateDevices`、`selectOptimalDevice`、`generatePostPath`、`asyncPostSend`、`handleCompletion` 和 `releaseSliceQuota`。同一 slice 如果换过设备，分别检查旧路径是否归还配额和新路径是否重新计入在途量。还要区分[运行中故障恢复](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/tent/failover.md)与请求提交时就没有可用路径。

从应用侧排查时，先记录实际命中的策略名称，再记录实际后端，最后看每个设备的字节和完成时间。只有最后一项才能回答[某一条 rail 是否拖慢整批](/mooncake/05-tent/01-design-overview/)。
