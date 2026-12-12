---
title: "vLLM 0.33.0 阅读指南"
slug: "overview"
weight: 0
description: "按设备和目标选择服务验证、CPU 演算与固定版本调试路径。"
---

vLLM 把不同请求的输入位置拼进同一次模型执行，并按块管理每条请求的中间结果。本栏源码采用 **0.33.0**。先选一项可以自己验证的结果，再进入实现。

| 手边的环境 | 从哪里开始 | 能核实什么 |
|---|---|---|
| Python 标准库 | [生成循环](/vllm/02-dl-fundamentals/05-llm-generation-process/) | 为什么输出上限为 1 时只要一次前向 |
| PyTorch CPU | [解码块](/vllm/02-dl-fundamentals/02-transformer-architecture/)和[注意力](/vllm/02-dl-fundamentals/03-attention-mechanism/) | 改变末尾输入后，因果掩码保护此前位置 |
| Linux ARM64 容器 | [短请求 HTTP 验证](/vllm/04-code-walkthrough/01-entry-points/) | 模型名、响应字段与输出上限 |
| NVIDIA CUDA 与模型权重 | [执行器与 Worker](/vllm/04-code-walkthrough/02-executor-worker/) | 实际后端、逐轮输入、前向与采样边界 |

## 沿着一条慢请求读源码

1. [服务入口](/vllm/04-code-walkthrough/01-entry-points/)先分清聊天模板、离线原始字符串与流式返回。
2. [请求生命周期](/vllm/04-code-walkthrough/06-request-lifecycle/)用两条请求共四个输入位置，对齐排队、已算和刚提交的输出。
3. [调度预算](/vllm/03-core-modules/04-scheduler/)和[块池引用](/vllm/03-core-modules/03-block-pool/)解释有空名额时为什么仍会等待。
4. [源码索引](/vllm/appendix/code-map/)列出具体文件、关键方法和观察字段。设备实现与运行器类型以本次进程实际选择为准。

[官方快速开始](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/getting_started/quickstart.md) · [进程架构](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/design/arch_overview.md)
