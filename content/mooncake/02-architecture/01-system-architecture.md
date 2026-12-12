---
title: "整体架构设计"
weight: 1
description: "用一次查找、一次读取和一个传输预算区分前缀索引、Store Master 与 Transfer Engine。"
---

同一条提示可能先触发一次前缀查询，再触发若干对象查询，最后才有字节移动。读 Mooncake v0.3.14 的架构时，先分清这三次操作。前缀索引知道哪些实例可能有缓存，Store Master 知道对象副本的位置，Transfer Engine 负责按地址传输。

## 从一次请求看三类标识

以路由器收到请求 R，候选实例为 P1、P2 为例。P1 的设备已经有第一块，另有两块可从共享池取回。路由器可以用 Conductor 的查询结果估计工作量，但是否将 R 交给 P1，还要看队列和本次部署的策略。

{{< trace >}}
title: "查位置、取描述、读内容"
actors: ["路由器", "索引", "P1", "Master", "持有者"]
steps:
  - from: 0
    to: 1
    label: "查询前缀"
    detail: "Conductor 根据引擎与 Store 先前发布的事件维护索引。查询需要与发布侧匹配的模型及上下文。"
  - from: 1
    to: 0
    label: "返回覆盖"
    detail: "按实例和介质返回可复用范围。此处还没有复制 KV。"
  - from: 0
    to: 2
    label: "选择 P1"
    detail: "假设本次选中 P1。P1 核实本地实际驻留的部分。"
  - from: 2
    to: 3
    label: "查对象 key"
    detail: "若使用 Store，连接器按具体布局构造缺少部分的对象键。"
  - from: 3
    to: 2
    label: "副本描述"
    detail: "Master 查租户与对象键，返回有效位置和读租约。"
  - from: 4
    to: 2
    label: "回填 KV"
    detail: "本例从持有者的内存取回两块，实际字节不经过前缀索引或 Master。"
{{< /trace >}}

| 问题 | 用什么找 | 找到之后还缺什么 |
|---|---|---|
| 这条请求优先送给谁 | 模型、租户、块长及 token 序列 | 当前负载、引擎实际命中 |
| 哪个副本可读 | 租户与对象 key | 描述符、持有者在线、传输完成 |
| 写进哪个设备槽 | 连接器分配的本地块号与注册区域 | 正确布局、完成通知及设备同步 |

[Conductor 的前缀表](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/conductor-architecture-design.md)和 [Master 的对象路由](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/store/metadata-management.md#master-side-index-per-tenant-object-routes)使用不同的键。后者按租户找到命名空间，再按对象键哈希定位记录。一个对象可以有多份副本。传输引擎还可能把一份副本的读请求拆成多个 slice。slice 大小不能用来反推模型的 token 块长。

## 另一个选择是同请求直传

若 P 与 D 只需交接当前请求，配套连接器可以直接传递目标位置和源块。P 的源缓冲必须保留到传输协议允许释放，D 的目的块也要等真正可用才能执行。此时不必为了交接再向 Store 发布可供以后查询的对象。[直传与共享池对照](/mooncake/02-architecture/02-request-lifecycle/)把两个例子画在一起。

聚合执行可以让一次请求的两阶段留在同一实例。拆分后可单独扩充预填充或解码资源，代价是交接所需的设备、带宽与协调时间。长提示的计算不再与同一个聚合 worker 上的解码直接争抢执行机会，但两池仍可能排队，公共网络也可能拥堵。

## 用传输量检查部署设想

沿用[每 token 320 KiB 的例子](/mooncake/00-beginner-guide/02-core-concepts/)，假设完整复制全模型的有效 KV，所有通路合计能持续提供 100 GB/s 的有效载荷带宽。下表只除以带宽，忽略排队、连接、布局转换和等待同步的成本。

| 位置数 | 有效载荷 | 理想复制时间 |
|---:|---:|---:|
| 4096 | 1.25 GiB | 13.42 ms |
| 32768 | 10 GiB | 107.37 ms |
| 131072 | 40 GiB | 429.50 ms |

以中间一行为例，`10 × 2³⁰ ÷ 10¹¹ × 1000 ≈ 107.37`。如果目标端已有一半，先查连接器是否识别并跳过这些块。若源与目标布局不同，还要核实分组、rank 和传输区域的切分，不能把模型总量直接当成单张网卡的计数。

## 如何看论文与部署记录

[FAST ’25 论文](https://www.usenix.org/conference/fast25/presentation/qin)研究 Kimi 服务如何在延迟目标下承接更多请求。开源组件各自只完成其中一部分工作。可以先跑 [Store 读写](/mooncake/00-beginner-guide/03-quick-start-tutorial/)或[独立 TE 写入](/mooncake/08-integration/03-python-api-overview/)，确定关注的是副本可读性还是地址传输，再通过[引擎集成](/mooncake/08-integration/)核对请求实际少算的 token。[v0.3.14 系统设计](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/architecture.md)
