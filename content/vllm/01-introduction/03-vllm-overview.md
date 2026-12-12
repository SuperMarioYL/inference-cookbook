---
title: "vLLM V1 的进程与请求边界"
weight: 3
description: "用一次在线文本生成区分 HTTP 进程、调度状态与设备调用，并找到各项限制的配置来源。"
---

发出一条聊天请求后，前端知道哪个连接在等待，核心知道哪一轮可以执行，设备侧知道怎样把输入和缓存槽送进模型。定位问题时，先判断缺少的是哪一种状态。

## 从同一条连接出发再回来

以下只讨论单机在线普通生成。图上按职责分列，具体进程数会随 API server 数量、并行方式和执行器配置变化。Executor 负责组织 worker 调用，单进程执行器可以让某些职责处于同一进程。

{{< trace >}}
title: "一条请求如何经过前端、核心和设备"
actors: ["API 前端", "核心", "执行侧"]
steps:
  - from: 0
    to: 0
    label: "R7 登记"
    detail: "API server 解析 messages。应用聊天模板并分词后，AsyncLLM 管理前端的响应通道。"
  - from: 0
    to: 1
    label: "送入请求"
    detail: "EngineCoreClient 向核心投递请求。用请求标识把输入和等待中的连接关联起来。"
  - from: 1
    to: 1
    label: "选择本轮工作"
    detail: "Scheduler 结合缓存命中、单轮预算与并发上限来选批。"
  - from: 1
    to: 2
    label: "调度结果"
    detail: "核心经 Executor 派发工作，worker 准备输入位置与块表。"
  - from: 2
    to: 1
    label: "返回采样结果"
    detail: "普通生成可能将前向和取样拆成两次调用。图中合并为一组交接。"
  - from: 1
    to: 0
    label: "发回新增 ID"
    detail: "核心更新请求进度，将 R7 的结果经客户端通道送回前端。"
  - from: 0
    to: 0
    label: "返回文本"
    detail: "输出处理器把已有 ID 还原为可发送的文本，HTTP 端点再写回 R7 的连接。"
{{< /trace >}}

沿同一请求调试时，先看 [AsyncLLM.add_request](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/async_llm.py#L397)，再通过 [CoreClient](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core_client.py#L286-L293) 找 [EngineCore.step](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py#L667-L697)。在前端进程打断点通常看不到 worker 的设备执行。打开[执行器篇](/vllm/04-code-walkthrough/02-executor-worker/)核对实际加载的模型执行器。

## 四个容易混淆的上限

| 约束 | 配置入口 | 示例中的含义 |
|---|---|---|
| 单请求上下文 | ModelConfig.max_model_len | 这条请求允许的总长度 |
| 同一轮的输入量 | SchedulerConfig.max_num_batched_tokens | 若只剩 6 个位置，长提示可能分段处理 |
| 同时参与的序列数 | SchedulerConfig.max_num_seqs | 名额用尽时，小请求也可能排队 |
| KV 存储 | CacheConfig 的块大小与缓存容量 | 剩余位置够不够写到设备缓存 |

这几项由 [VllmConfig](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/vllm.py) 组织。一次可提交 8 个输入位置不代表模型只支持长度 8，也不意味着能运行 8 条新请求。[单轮调度例子](/vllm/03-core-modules/04-scheduler/)给出有预算却分不到块的情况。

## 两个人发送同一份文档

两条消息的可见文字相同，还要确认模板、特殊 token 和影响共享的上下文。若前一条请求已经算出可用的整块，后一条才有机会跳过它们。两条请求仍分别保存采样历史、停止条件和输出通道。

沿[完整链路](/vllm/04-code-walkthrough/06-request-lifecycle/)检查两份请求在哪一轮共同执行。若只看到排队增长，查调度预算和可用块。若设备已返回 ID 但客户端未见文字，查[反分词与流式返回](/vllm/04-code-walkthrough/05-output-processing/)。

[架构设计](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/design/arch_overview.md) · [EngineCore 实现](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py)
