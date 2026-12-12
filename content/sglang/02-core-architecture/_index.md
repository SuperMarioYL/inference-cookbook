---
title: "核心架构篇"
linkTitle: "核心架构篇"
weight: 2
description: "按请求的去程、设备执行和回程，查找各进程持有的状态。"
---

拿到一条[流式请求](/sglang/02-core-architecture/04-request-lifecycle/)，先记下内部请求标识。沿下面三段路径追踪它，能分清请求还在等、已经在算，还是已有 ID 却未显示文字。

| 位置 | 谁接手 | 观察对象 |
|---|---|---|
| 输入 | [TokenizerManager](/sglang/02-core-architecture/05-tokenizer-manager/) | 输入 ID、请求行与等待事件 |
| 调度和执行 | [Scheduler](/sglang/02-core-architecture/06-scheduler-deep-dive/)、[ModelRunner](/sglang/02-core-architecture/08-model-runner/) | 当轮成员、逻辑位置与物理写槽 |
| 返回 | [Detokenizer](/sglang/02-core-architecture/07-detokenizer/) | 未确认的尾部与可发送文本 |
