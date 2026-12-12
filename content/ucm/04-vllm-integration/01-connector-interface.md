---
title: "vLLM V1 Connector 中一次命中的调用顺序"
description: "跟踪 128 个本地命中和 256 个外部命中怎样变为设备块 19、8 上可供前向读取的 KV。"
weight: 1
---

假设引擎已经在 HBM 找到 128 个前缀 token，外部还保存着连续的后两个块。connector 查询的是本地命中之后新增的可复用部分。如果本步的块长为 128，每个额外完整块对应 128 个 token。该请求新增外部命中 256 个，连同本地一共覆盖 384 个。

|阶段|接口|此时可知道什么|
|---|---|---|
|本地命中后|`get_num_new_matched_tokens`|请求在本地已算过的长度，以及外部可补的长度与加载安排|
|引擎分配目标块后|`update_state_after_alloc`|本步分给该请求的块和要读取的数据范围|
|组装执行批次|`build_connector_meta`|scheduler 交给 worker 的 load / dump 信息|
|worker 执行|`start_load_kv`、`wait_for_layer_load`|本步加载任务何时开始，使用某层前必须等待什么|
|保存与结束|`save_kv_layer`、`wait_for_save`、`get_finished`|数据何时写出、哪些异步任务可以释放关联资源|

## 让三个块走完整条路径

下面固定一条请求 R，三个公共块之后还有一个新问题。这里的编号是调度阶段拿到的示例值。为了看清交接，将同一 connector 的调度角色和执行角色分别标在两侧。

{{< trace >}}
title: "从新增 256 个位置到本层可读"
actors: ["调度侧", "块池", "执行侧", "Store"]
steps:
  - from: 0
    to: 1
    label: "查询 R 的设备前缀"
    detail: "块长 128，已有第一个完整块。"
  - from: 1
    to: 0
    label: "本地 128"
    detail: "从本地覆盖的边界继续查，不能重复把它算作外部收益。"
  - from: 0
    to: 3
    label: "查后续连续块"
    detail: "调度侧通过 connector 查询外部存储。"
  - from: 3
    to: 0
    label: "再补两块"
    detail: "折合 256 个 token。合计覆盖 384 个位置，此时还没有给加载任务指定地址。"
  - from: 0
    to: 1
    label: "申请设备槽"
    detail: "本例给后两块分配物理块 19 和 8。分配结果进入 update_state_after_alloc。"
  - from: 0
    to: 2
    label: "R 与目标 19、8"
    detail: "build_connector_meta 汇集本轮任务。工作进程还要把块号对应到本机的张量。"
  - from: 2
    to: 3
    label: "按目标启动加载"
    detail: "执行侧进入 start_load_kv。完整块和逐层路径的实际等待点可能不同。"
  - from: 3
    to: 2
    label: "可用后继续"
    detail: "本层需要的数据已就绪，再处理未覆盖的问题。"
{{< /trace >}}

图中的“再补两块”是把存储结果换算到调度语义之后的增量。后端的连续命中下标、块数和 token 数必须分开记录。保存新 KV 发生在模型产生相应数据之后，参见[传输依赖](../05-shared-infrastructure/01-transport-layer.md)。

同名回调在 Direct、LayerWise、混合布局路径上承担的实际工作不同。有的路径在一处组织整段加载，有的把等待分摊到各层。跟踪日志时先确认创建的 connector 类型，再查看实现。[外层分派和具体实现](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/integration/vllm/ucm_connector.py)

用一次冷请求和一次外部命中请求做调试。若查询给出新增 token、却没有实际 load，继续检查调度后的目标块、worker 收到的元数据和模型前向的启动顺序。[混合布局加载问题修复](https://github.com/ModelEngine-Group/unified-cache-management/releases/tag/v0.9.1)
