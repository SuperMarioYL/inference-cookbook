---
title: "执行器与 Worker"
weight: 2
description: "追踪一次 SchedulerOutput 如何到达设备，理解 worker 初始化、执行中间状态与单独采样的返回值。"
---

[调度器](/vllm/03-core-modules/04-scheduler/)说“这轮执行 A 的一个位置、B 的三个位置”，还需要有人把这份计划交给设备。Executor（执行器）决定工作如何派发。Worker（工作进程内的执行对象）掌握本地设备，交给 ModelRunner 准备实际输入并运行模型。

## 先确认当前进程运行哪个对象

0.33.0 中 V1 指引擎架构。同一路径里的 GPU 模型执行器又有两种实现。先看[执行器的选择](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/executor/abstract.py#L64)，再看 [Worker 的 _make_model_runner](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_worker.py#L570-L586)。若断点只打在另一种实现里，服务即使持续输出也不会命中。

| 观察点 | 记录什么 | 如何解释 |
|---|---|---|
| Executor.get_class | 分布式后端与返回类型 | 单进程、进程间派发、Ray 等组织方式不同 |
| worker.init_device | 进程号、全局 rank、local rank、设备 | rank 是并行组内的编号，本机设备号要另查 |
| worker._make_model_runner | use_v2_model_runner 与实际类型所在模块 | 普通 GPU 路径可能进入 gpu_model_runner.py 或 gpu/model_runner.py |
| 模型执行前 | 所选模型、缓存组、注意力后端 | 决定如何解释输入、块表和设备缓冲 |

## 一个 CUDA worker 如何启动

{{< trace >}}
title: "一个 CUDA worker 的启动次序"
actors: ["执行器", "Worker", "设备"]
steps:
  - from: 0
    to: 1
    label: "创建本地 worker"
    detail: "示例只有一张卡，记录 rank 0 和模型配置。"
  - from: 1
    to: 2
    label: "绑定设备"
    detail: "初始化本地运行环境，建立所需的进程组。多卡时要同时检查其他 rank。"
  - from: 1
    to: 1
    label: "选择 runner"
    detail: "从配置选择实现，之后逐批调用会重复使用这个对象。"
  - from: 1
    to: 2
    label: "载入权重"
    detail: "模型加载器将检查点中的相应参数放到目标设备。"
  - from: 1
    to: 2
    label: "准备 KV 空间"
    detail: "依据可用容量和缓存规格初始化缓存。图捕获等准备工作取决于配置。"
  - from: 0
    to: 1
    label: "提交首批"
    detail: "权重和缓存就绪后，才开始本例的请求计算。"
{{< /trace >}}

[设备初始化](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_worker.py#L449)和[权重加载](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_worker.py#L594)属于启动过程。若首批一直没入场，先分清加载、容量分析、编译、捕获分别走到了哪里。

## 为什么 execute_model 返回 None 后还能生成文字

以下固定普通文本生成、单卡、无流水线并行，使用 `v1/worker/gpu_model_runner.py`，沿 `EngineCore.step` 而非批次队列调试。核心发出一次非阻塞执行，得到一个未来结果。该结果解析为 None 时，核心再取样。模型前向产生的 logits（词表分数）留在执行侧，中间不必交给调度器。

{{< trace >}}
title: "一批输入分两次调用完成"
actors: ["核心", "执行器", "模型执行器"]
steps:
  - from: 0
    to: 1
    label: "execute_model"
    detail: "核心发送 SchedulerOutput。执行器负责把调用派发给本地 worker。"
  - from: 1
    to: 2
    label: "准备与前向"
    detail: "示例中 A、B 共四个输入位置，先准备 token ID、位置和缓存写入槽。"
  - from: 2
    to: 2
    label: "保存中间状态"
    detail: "把调度信息、logits 和后续采样所需数据放入 execute_model_state。"
  - from: 2
    to: 1
    label: "返回 None"
    detail: "本次前向已启动，没有在这个返回值里携带词表分数。"
  - from: 1
    to: 0
    label: "取得结果"
    detail: "核心取得未来结果，发现还需采样。"
  - from: 0
    to: 1
    label: "sample_tokens"
    detail: "此时可带上语法约束，普通无约束请求不需要额外的词表限制。"
  - from: 1
    to: 2
    label: "取用已存状态"
    detail: "执行侧使用本批 logits 得到各请求的新增 ID。"
  - from: 2
    to: 0
    label: "结果经执行器返回"
    detail: "核心取到对应批次的模型结果，将它与原调度输出一同交给调度器。"
{{< /trace >}}

可按下面的顺序设置断点。每步都要用批次与请求索引核对，特别是启用异步调度时。

1. [核心的提交与取样分支](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py#L677-L693)检查 `future.result()` 的实际值。已经有结果时不会再次调用采样。
2. [执行器的方法](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/executor/abstract.py#L254-L295)与 [Worker 的分发入口](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_worker.py#L1327-L1355)把执行与采样分别暴露给调用方。
3. [保存 ExecuteModelState 并返回](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_model_runner.py#L4233-L4252)后，转到 [sample_tokens](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_model_runner.py#L4270-L4296)。遇到池化、跨流水段传递或只处理 KV 连接器时，要按具体返回类型追踪。
4. [ModelRunnerOutput](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/outputs.py#L267-L282)用 `req_ids`、`req_id_to_index` 与 `sampled_token_ids` 保持请求到输出行的对应关系。不同请求这一轮得到的 ID 数量可能不同。

## 多卡时哪两种通信容易混在一起

一次控制调用可能要求多个 worker 执行同一方法。设备计算中又可能发生集合通信。这两个时刻都出现“多个参与者”，传输的对象完全不同。

| 边界 | 例子 | 卡住时先看 |
|---|---|---|
| 执行器到 worker | 发送本轮计划或初始化命令 | 各 worker 是否收到同一轮调用、是否有进程先退出 |
| 同段张量并行 | 两个行分片算出局部积，再对相同形状的结果求和 | 各 rank 是否进入同一组、同一位置的 collective |
| 流水段之间 | 上一段把中间激活传给下一段 | 发送与接收的批号、形状和先后次序 |

[模型前向](/vllm/04-code-walkthrough/03-model-forward/)展开第二步中实际计算的内容。[分布式推理](/vllm/05-advanced-topics/03-distributed-inference/)用四张卡演示一次层内归约和跨段传送。
