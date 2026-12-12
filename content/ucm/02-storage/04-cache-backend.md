---
title: "Host Cache 在读取和写回时的职责"
description: "用两个任务读取同一分片说明共享 Host 缓冲的填充责任、就绪条件和两次独立的设备复制。"
weight: 4
---

在 `Cache|Posix` 中，Cache 层位于设备与 POSIX 后端之间。读取时，Host 层已有的数据可以直接送到设备；缺失的数据还要等待后端读取。保存时，设备缓冲必须在相应复制结束后才可复用。[管线用法](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/docs/source/user-guide/prefix-cache/pipeline_store.md)

|调试入口|观察内容|
|---|---|
|[CacheStore](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/cache/cc/cache_store.cc)|查询、加载和写出如何委派给具体组件|
|[load 队列](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/cache/cc/load_queue.cc)|哪些 shard 已在本层，哪些仍需等待后端|
|[dump 队列](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/cache/cc/dump_queue.cc)|写入和缓冲释放的顺序|
|[传输缓冲](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/cache/cc/trans_buffer.cc)|任务操作的主机缓冲及生命周期|

调优时重复同一请求三次并按时间记录设备、Host、文件后端命中。第一次一般写外部存储，后面两次可能在不同层已命中。只比较总 TTFT 很难知道 Host 缓冲究竟省去了哪次磁盘读取。应结合[后端加载份额](../05-shared-infrastructure/02-metrics-observability.md)解释数据。

## 谁发起下层读，谁等同一份数据

`LoadQueue::DispatchOneTask` 将一次 load 按 shard 展开。对每个 shard，从 `TransBuffer` 取出句柄：缓冲已就绪可以进入 H2D；尚未就绪且本任务是 owner 时，才提交从后端填充这块 Host 缓冲的请求。其他使用同一份缓冲的任务可以等待相应的 ready 状态。随后 `TransferOneTask` 处理等待和 H2D。即使上层只有一个 block，内部也可能产生多个 shard，指标分母必须与观察的层一致。[加载队列](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/cache/cc/load_queue.cc)

设同一层的块拆成 X、Y 两个分片。下面只跟踪 X。两个任务在同一 Host 缓冲范围内都要读 X，设备目的地址却不同。

{{< trace >}}
title: "同一份 X，一次填充和两次设备复制"
actors: ["任务 A", "任务 B", "共享缓冲", "文件端"]
steps:
  - from: 0
    to: 2
    label: "取 X，负责填充"
    detail: "缓冲尚未就绪。A 取得这次填充的责任。"
  - from: 0
    to: 3
    label: "发起一次读"
    detail: "由 A 所在的加载队列申请下层读取，目标是共享的 X。"
  - from: 1
    to: 2
    label: "也取 X，等待"
    detail: "B 获得同一份缓冲的句柄，不必为同一份在途数据另读一次。"
  - from: 3
    to: 2
    label: "填充 X"
    detail: "X 可供复制后，两个等待者分别继续。"
  - from: 2
    to: 0
    label: "复制到 D0"
    detail: "A 的设备目标是 D0。"
  - from: 2
    to: 1
    label: "复制到 D1"
    detail: "B 的设备目标是 D1。两次复制不要求按图中次序串行。"
{{< /trace >}}

若 Y 已在主机，Y 就没有 X 的文件读取阶段。按任务数、按逻辑块数、按下层实际处理的分片数统计会得到不同结果。

## 写回端的两个队列

`DumpQueue` 接收任务后由 dispatch 线程处理设备到 Host 的复制；对带 prerequisite 的任务，先确认源设备的计算已到达指定事件。按 shard 获取缓冲后，已经形成的后端描述会送往 `BackendDumpStage`。由此可以分别计时队列等待、等待前置事件、准备缓冲、传输和下层持久化。一次 `dump` 提交很快，只能说明调用者迅速排入队列。[写出队列](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/cache/cc/dump_queue.cc)

## 看指标时先找读的是哪一份

例如统计窗口中本层处理 8 个 shard，其中 2 个需要等待后端，分层指标可以估计其中 6 个由 Cache 层直接供应。它是这组已发生加载的来源分布；只有再结合外部总命中率，才能讨论整个请求流里 Host cache 的贡献。增大 `cache_buffer_capacity_gb` 前，先检查缓存容量是否真的限制了热工作集，以及多个 DP 实例在主机上共占多少 Host 内存。
