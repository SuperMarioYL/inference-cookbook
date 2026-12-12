---
title: "从 HTTP 请求到第一个输出 token"
weight: 6
description: "跟踪 A、B 两条请求共享前缀后的一次拼批，区分请求状态、等待队列和首个可见文本。"
---

A 已算完 32 个输入位置并采样出第一个新 token。此时 B 带同样的前 32 个位置和 3 个独有位置进入。假设两个整块都已可用、两条请求的缓存键一致、本轮预算为 4。B 要等 A 整条生成结束才能开始吗？

## 一次请求怎样与另一个请求拼批

不需要。在这个例子里，A 的新 token 尚未写入缓存，本轮占 1 个输入位置。B 只需再处理它的 3 个独有位置。设备本轮共处理 4 个位置。以下以 A、B 代称两条请求的内部标识，真实服务需记录外部与内部 ID 的对应。

{{< stateboard >}}
title: "四个输入位置怎样变成两条输出流"
rows: ["输入行", "所属请求", "逻辑位置", "本轮取样"]
steps:
  - title: "排入两条请求"
    detail: "A 需要输入上次刚采样的 token，B 从前两个整块之后继续。"
    cells: [["0", "1", "2", "3"], ["A", "B", "B", "B"], ["32", "32", "33", "34"], ["·", "·", "·", "·"]]
    focus: [[1, 0], [1, 1]]
  - title: "模型处理四行"
    detail: "A、B 都有位置 32，属于各自的序列，写入不同后缀槽。"
    cells: [["0", "1", "2", "3"], ["A", "B", "B", "B"], ["32", "32", "33", "34"], ["·", "·", "·", "·"]]
    focus: [[2, 0], [2, 1]]
  - title: "各取末行"
    detail: "A 取第 0 行生成第二个输出，B 取第 3 行生成首个输出。假定两者都没有提前结束。"
    cells: [["0", "1", "2", "3"], ["A", "B", "B", "B"], ["32", "32", "33", "34"], ["A2", "·", "·", "B1"]]
    focus: [[3, 0], [3, 3]]
{{< /stateboard >}}

| 请求 | 提示长度 | 本轮开头已算 | 本轮新增输入 | 轮后已算 | 生成数变化 |
|---|---:|---:|---:|---:|---|
| A | 32 | 32 | 1 | 33 | 1 → 2 |
| B | 35 | 32 | 3 | 35 | 0 → 1 |

B 的 32 是查到的可用前缀。若 B 的提示也恰好长 32，这个结果会变。看[整块命中的限制](/vllm/03-core-modules/02-kv-cache-manager/)，算一算 B 在这种情况下还剩多少位置要处理。

## 从 HTTP 追踪到输出端

| 时刻 | 谁持有状态 | 可检查的证据 |
|---|---|---|
| 收到聊天请求 | API server / AsyncLLM | 消息经聊天模板和 tokenizer 转为输入，前端保存接收输出的状态。 |
| 加入引擎 | EngineCore / Scheduler | 请求进入等待集合。已有 KV 块、token 预算和执行容量影响它何时进入一个批。 |
| 执行前向 | Executor / Worker | worker 根据调度结果准备输入和块表，执行模型并生成或返回供采样的结果。 |
| 收到新 token | Scheduler / OutputProcessor | 引擎更新每个请求的进度。前端把增量 token 转成文本，按流式或完整响应交回 HTTP 客户端。 |
| 达到停止条件 | 引擎与前端 | 停止条件可能是结束标记、长度限制或取消。请求退出后释放自己的块引用。 |

前端入口可从 [AsyncLLM.add_request](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/async_llm.py#L397) 和[接收核心输出的循环](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/async_llm.py#L856)进入。核心的[普通 step](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py#L667-L697)依次调度、提交执行、必要时采样、更新请求。对照[执行器](/vllm/04-code-walkthrough/02-executor-worker/)与[输出处理](/vllm/04-code-walkthrough/05-output-processing/)，检查 B 的新 ID 是否已交给正确的输出通道。

## 区分等待、运行和终止状态

以下只画本地普通文本调度。等待队列是一种容器。`RequestStatus` 是请求自己的字段。两个请求可以排在同一队列中，却有不同状态。

```mermaid
flowchart TD
    W["WAITING<br/>首次等待"] -->|首次准入| R["RUNNING"]
    R -->|抢占| P["PREEMPTED<br/>回等待队列"]
    P -->|恢复| R
    R -->|EOS 或长度等| F["结束"]
```

[抢占时](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L1817-L1843)会归还请求所持资源并重置计算进度。[恢复时](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L1557-L1573)调度器识别 PREEMPTED，记录为恢复请求，再直接改为 RUNNING。它重新排队时仍带有被抢占的标记。语法准备、远端 KV 等待、取消和各种结束状态可查[完整枚举](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/request.py#L370-L391)。

## 首个 token 的时间究竟花在哪里

记录同一请求的发送、前端投递、首次入批、最后一段预填充完成、首个输出 ID、客户端收到首段非空文本六个时刻。客户端的首个网络字节可能只包括 HTTP 头，首个 SSE 事件也可能只带角色。若测的是用户看到内容前的等待，就要明确取首个非空文本。

跨进程或跨机取时间差前先确认时钟基准。无法对齐时，分别报告客户端端到端间隔和各进程内部的持续时间。不要用两台未同步机器的绝对时间直接做减法。

[进程边界](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/design/arch_overview.md) · [EngineCore](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py) · [输出状态](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/output_processor.py)
