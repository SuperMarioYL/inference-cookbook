---
title: "GPU 怎样发出专家消息并合并结果"
weight: 3
description: "跟踪两条专家消息的字节布局、远端地址和按来源行的加权归并。"
---

同一个 token 要发给两个远端专家。源 rank 必须记住它原来在输入中的位置，发出两份专家输入，最后把两个结果加权放回原行。下面沿 Mooncake v0.3.14 的常规低延迟 EP 路径阅读，选 CUDA 分支，区分 BF16 和 FP8 两种传输布局。其他设备和 ElasticBuffer 有不同实现。

## 先算消息字节，再算目的地址

[dispatch 代码](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-ep/include/mooncake_ep_dispatch.cuh#L138-L153)在隐藏向量前预留一个 `int4`，这里指 CUDA 的四个 32 位整数组成的 16 字节向量。它容纳来源 token 下标和保留字段。后面紧跟隐藏向量。FP8 时每 128 个通道需一个 4 字节尺度。

假设 `kHidden = 7168`。下表偏移从零开始，区间右端不包含在内。实际传输还可能有控制消息和协议开销。

| 字段 | BF16 字节区间 | FP8 字节区间 |
|---|---|---|
| 来源下标及保留区 | [0, 16) | [0, 16) |
| 隐藏向量 | [16, 14352) | [16, 7184) |
| 56 个尺度 | 无 | [7184, 7408) |
| 每条消息 | 14352 B | 7408 B |

```python
hidden = 7168
assert hidden % 128 == 0
bf16 = 16 + hidden * 2
fp8 = 16 + hidden + (hidden // 128) * 4
assert (bf16, fp8) == (14352, 7408)
assert bf16 % 16 == fp8 % 16 == 0
```

只算有效内容，FP8 消息比 BF16 多出来的尺度使总长略高于 BF16 的一半。用于归并的返回槽采用另一种布局，[combine 实现](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-ep/include/mooncake_ep_combine.cuh#L119-L120)按隐藏宽度乘 BF16 元素大小计算，不能直接套用上表带头部的发送长度。

## 找到远端槽

假定每个本地专家为每个来源 rank 预留四个槽，共两个 rank。将本地专家编号、来源 rank、槽号依次展开，就是该消息相对接收缓冲起点的槽序号。

{{< stateboard >}}
title: "专家 1 收到来自 rank 0 的第三条消息"
rows: ["本地专家", "来源 rank", "槽序号范围", "本次写入"]
steps:
  - title: "按专家分区"
    detail: "每个专家有 2 × 4 个槽。专家 0 使用前八个，专家 1 使用后八个。"
    cells: [["0", "0", "1", "1"], ["0", "1", "0", "1"], ["0–3", "4–7", "8–11", "12–15"], ["·", "·", "·", "·"]]
    focus: [[0, 2], [0, 3]]
  - title: "按来源分区"
    detail: "来源为 rank 0，所以选择专家 1 的前四个槽。"
    cells: [["0", "0", "1", "1"], ["0", "1", "0", "1"], ["0–3", "4–7", "8–11", "12–15"], ["·", "·", "·", "·"]]
    focus: [[1, 2], [2, 2]]
  - title: "计算槽内偏移"
    detail: "第三条在该分区中的编号是 2，最终槽为 8 + 2 = 10。使用 FP8 时，起始偏移是 74080 字节。"
    cells: [["0", "0", "1", "1"], ["0", "1", "0", "1"], ["0–3", "4–7", "8–11", "12–15"], ["·", "·", "10", "·"]]
    focus: [[3, 2]]
{{< /stateboard >}}

源码中的 [`dst_ptr` 计算](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-ep/include/mooncake_ep_dispatch.cuh#L259-L271)可化成 `((本地专家 × rank 总数 + 来源 rank) × 每来源容量 + 槽号) × 消息字节数`。访存越界时，除检查槽号和最大 token 数，还应检查两端是否对消息长度有同一约定。

## 谁构造并发出传输

在发送分支中，`sm_id` 来自 `blockIdx.x`，这里用的是线程块的逻辑编号。它不足以说明这个块固定驻留在哪个物理 SM。假设模板参数让每个块包含 8 组、每组 4 个 warp，则一个块有 32 个 warp。CUDA 分支把最后一个 warp 分配给计数路径，其余参与数据工作。若线程号是 160，warp 编号为 5，组号为 1，组内编号为 1。可与[线程分工和平台分支](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-ep/include/mooncake_ep_dispatch.cuh#L112-L176)对照。

| 路径 | 提交者和数据移动 |
|---|---|
| 主机驱动的常规 verbs 示例 | CPU 准备工作请求并投递，网卡执行数据移动 |
| 此处的设备侧 RDMA 分支 | GPU 侧代码通过 `mc_rdma_put` 发起操作，网卡执行数据移动 |
| 本地或可映射的设备间路径 | `mc_route_put` 返回可写地址时，warp 协作直接复制 |

IBGDA 让 GPU 在设备代码中推进网络操作。连接建立、内存注册和资源初始化仍有各自的前置条件。实际进入哪个分支，可以从 [`mc_route_put` 的返回值](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-ep/include/mooncake_ep_dispatch.cuh#L268-L303)开始追踪。向量化一次能处理多少数据取决于消息长度、活跃线程和展开宽度，不能从隐藏维度单独推出循环次数。

## 回到原来的 token 行

{{< trace >}}
title: "同一行发给两个专家，返回顺序可以不同"
actors: ["源 rank", "专家 A", "专家 B", "原行归并"]
steps:
  - from: 0
    to: 1
    label: "行 3，权重 0.75"
    detail: "路由为输入行 3 选择专家 A 与 B。权重由源端在归并时使用。"
  - from: 0
    to: 2
    label: "行 3，权重 0.25"
    detail: "第二份输入去往另一个专家。两份消息都保留来源位置。"
  - from: 2
    to: 3
    label: "B 先返回 8"
    detail: "这里只看向量的一个分量。按对应位置记录结果，仍需等待另一项。"
  - from: 1
    to: 3
    label: "A 后返回 4"
    detail: "相同来源位置的两个结果已齐。"
  - from: 3
    to: 0
    label: "写回 5"
    detail: "按专家对应的权重得到 0.75 × 4 + 0.25 × 8 = 5。原行归并发生在源端。"
{{< /trace >}}

[加权归并](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-ep/include/mooncake_ep_combine.cuh#L382-L434)按输入行和 Top-K 索引取对应结果。不要把先返回的值配给第一项权重。读双缓冲时还应跟踪[当前区与下一块清理区](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-ep/src/mooncake_ep_buffer.cpp#L678-L685)。索引翻转只说明选择了不同区域，前一轮访问尚未完成时，不能仅凭编号变化就复用原区域。
