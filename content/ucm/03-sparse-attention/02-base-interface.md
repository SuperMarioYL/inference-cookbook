---
title: "UcmSparseBase 接口设计"
description: "用一个两层、两步的请求区分请求状态、批次元数据和每一层的稀疏注意力钩子。"
weight: 2
---

一条请求 R 运行两步，模型有两层。假设每步都经过两个注意力层、每层只调用一次对应钩子。R 的请求状态只需初始化一次，执行端却会遇到四次 `attention_begin`。只用请求号记录选择结果，第二层就可能覆盖第一层的记录。

## 哪些状态可以跨层或跨步保留

{{< trace >}}
title: "请求 R，两个调度步，四次层内处理"
actors: ["调度器", "执行端", "注意力层"]
steps:
  - from: 1
    to: 1
    label: "登记设备缓存"
    detail: "初始化时登记 KV 张量引用。这份设备对象可以服务多条请求。"
  - from: 0
    to: 0
    label: "建立请求 R"
    detail: "记录提示与请求级状态。估算可用槽，确认实际分配。"
  - from: 0
    to: 1
    label: "第 1 步的批次"
    detail: "传递本步的请求信息。执行端把稀疏元数据关联到本次执行。"
  - from: 1
    to: 2
    label: "第 1 步，层 0、1"
    detail: "各层分别准备输入，计算后更新自己的记录。结束一层不等于请求结束。"
  - from: 0
    to: 1
    label: "第 2 步的批次"
    detail: "R 继续运行，但本步调度长度与块表可以改变。"
  - from: 1
    to: 2
    label: "第 2 步，层 0、1"
    detail: "仍按层号选择历史，分别核对两次 begin 和 finished。"
  - from: 1
    to: 1
    label: "清理 R"
    detail: "请求结束时两侧分别清理请求状态，批次内的其他请求可继续。"
{{< /trace >}}

## 调度侧与执行侧的接口

`UcmSparseBase` 的构造参数为 `vllm_config` 和 `UcmSparseRole`。配置对象由实际引擎构造，role 决定当前进程是调度侧还是执行侧。两端使用的 `UcmSparseMetadata` 表达一批请求需要的计算信息。[基类与参数](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/sparse/base.py)

|问题|实际钩子|
|---|---|
|请求何时建立、按什么 token 建立|`request_begin(request_id, prompt_token_ids)`|
|调度器估计占用并分配块之后怎样更新|`estimate_num_slots_sparsed(request)`、`update_state_after_alloc(request, num_blocks)`|
|如何把本步请求与注意力元数据放在一起|`build_sparse_meta` 接收 scheduler output、requests、input batch 和 attention metadata|
|每层在哪个时刻能准备与释放操作|`attention_begin` 和 `attention_finished` 以层名、forward context 和张量为界|
|如何清理 worker 中的请求状态|`request_finished_in_worker(request_id)`|

追踪同一请求时，把请求 ID、调度步和层号记录在一起。不同请求可能恰好有相同的 token 数。


调用关系由平台集成和具体方法决定。上图用于辨认生命周期，没有规定每一步都发起检索。调度侧关注请求要多少槽、实际分到了哪些块。执行端需要知道当前批次的行、层名与设备张量。对照 [v0.9.1 基类的两组接口](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/base.py#L145-L322)时，可以从 `bind_sparse_metadata` 追到 `clear_sparse_metadata`，再与更晚发生的 `request_finished_in_worker` 比较。

## 工厂与扩展路径

`create_sparse_method(config, role)` 从 `config.kv_transfer_config` 找到 `ucm_sparse_config`，以配置映射的第一个方法名查注册表。注册时保存延迟导入的 loader，成功创建后把真实 vLLM 配置和 role 交给算法构造函数。下面是 ESA 官方示例中配置的缩写；应只选择该次实验要运行的方法。

```yaml
ucm_sparse_config:
  ESA:
    sparse_ratio: 0.3
    min_blocks: 4
    init_window_sz: 1
    local_window_sz: 2
    retrieval_stride: 5
```

在这个 tag，`ESA`、`GSAOnDevice`、`KVStarMultiStep`、`Blend` 有实际注册。若要增加自己的实现，需要满足基类的调度侧和 worker 侧契约，在工厂注册真实模块，并与引擎已安装的 hook、设备 kernel 和支持的模型配对。能导入一个类只验证加载；仍应对同一输入检查选择的块和输出质量。[工厂](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/sparse/factory.py) · [ESA 完整运行示例](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/examples/offline_inference_esa.py)
