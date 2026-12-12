---
title: "系统架构与部署模式导读"
slug: "readme"
description: "从一条用户请求入手，分清 frontend、路由器与推理引擎的职责，再决定一次完整推理交给聚合 worker，还是拆到 P 与 D。"
weight: -1
---

先找一条请求的时间花在哪里，再判断是否值得拆开两个阶段。

1. [推理基础](/dynamo/01-architecture-overview/01-llm-inference-basics/)和[多轮对话](/dynamo/01-architecture-overview/02-industry-challenges/)分别给出时间与重复计算的口径。
2. 沿[设计取舍](/dynamo/01-architecture-overview/03-dynamo-design-philosophy/)与[组件路径](/dynamo/01-architecture-overview/04-system-architecture/)确定谁选择实例、谁生成结果。
3. 再看[部署方式](/dynamo/01-architecture-overview/05-deployment-modes/)，用同样的设备预算比较聚合与分离。

[Dynamo 阅读指南](/dynamo/00-overview/overview/) · [下一章 · 运行时与服务发现导读](/dynamo/02-runtime-layer/readme/)
