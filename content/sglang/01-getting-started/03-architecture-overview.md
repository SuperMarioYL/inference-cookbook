---
title: "SGLang 文本服务的进程和状态"
weight: 3
description: "把同一请求的三个 IPC 消息对应到分词、调度和反分词进程，区分启动工作与逐轮执行。"
---

在线文本服务中，前端面对的是独立 HTTP 连接，设备面对的却是每轮重新组合的输入。让两者对应起来的是请求标识。以下固定单机、普通生成、使用分词器和单个调度实例。TP、DP、独立 tokenizer worker 和分离部署会改变实际进程数。

## 进程边界和状态

```mermaid
flowchart TD
    C["HTTP 客户端"] -->|消息| F["前端进程<br/>TokenizerManager"]
    F -->|分词请求| S["调度进程<br/>队列与批次"]
    S -->|一批 ID| D["反分词进程<br/>DecodeStatus"]
    D -->|文本增量| F
    F -->|响应流| C
```

模型执行侧在调度组织下接收批次。不要按类名猜进程数。先记录本机 PID 与 rank，再核实 `Scheduler`、模型 worker、`ModelRunner` 实际位于哪些进程。加载模型、创建缓存池和选择后端属于启动阶段，后续各轮重复的是准备输入、运行模型和收取结果。

## 各进程之间传什么

普通路径用 ZeroMQ 在进程之间交接消息。下图用 R7、R8 标记两条连接。两条请求可以同时等待，只有 R8 有增量时，R7 的连接无需收到任何内容。

{{< trace >}}
title: "R7 如何穿过三个进程"
actors: ["分词管理器", "调度器", "反分词器"]
steps:
  - from: 0
    to: 1
    label: "登记并发送 R7"
    detail: "TokenizedGenerateReqInput 携带 R7 的输入 ID 和采样参数。前端保留等待状态。"
  - from: 0
    to: 1
    label: "再发 R8"
    detail: "R7 正在等待，前端可以继续登记与投递另一条请求。"
  - from: 1
    to: 2
    label: "R8 先有新 ID"
    detail: "BatchTokenIDOutput 中按请求携带输出。这里先跟踪 R8 的结果。"
  - from: 2
    to: 0
    label: "R8 的文字"
    detail: "BatchStrOutput 把可发送内容交回前端，前端只唤醒对应的 R8。"
  - from: 1
    to: 2
    label: "收到 R7 的结果"
    detail: "调度器又交出一批 ID，这次包含 R7。"
  - from: 2
    to: 0
    label: "R7 的文字"
    detail: "根据 R7 独立保存的解码进度构造新增文本，再回到 R7 的连接。"
{{< /trace >}}

| 消息 | 方向 | 内容 |
|------|------|------|
| `TokenizedGenerateReqInput` | TM → Scheduler | Token IDs, 采样参数 |
| `BatchTokenIDOutput` | Scheduler → DT | 生成的 Token IDs |
| `BatchStrOutput` | DT → TM | 解码后的文本 |

## 如果卡在了中间

- HTTP 已接收却没有分词结果，检查聊天模板、输入类型和[请求登记](/sglang/02-core-architecture/05-tokenizer-manager/)。
- 请求已在队列但没有进入批次，比较[排序、预算和可用槽](/sglang/02-core-architecture/06-scheduler-deep-dive/)。
- 已经生成新的 ID，前端却暂时没有可见文字，检查[反分词尾部](/sglang/02-core-architecture/07-detokenizer/)和流式发送条件。
- 同一批卡在通信，比较各个 rank 最后进入的算子和同一次集合通信的到达顺序。

[下一篇按事件检查一次流式响应](/sglang/02-core-architecture/04-request-lifecycle/)。

[输入与输出管理](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py) · [调度器](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py) · [反分词](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/detokenizer_manager.py)
