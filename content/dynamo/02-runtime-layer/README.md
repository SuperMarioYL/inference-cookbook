---
title: "运行时与服务发现导读"
slug: "readme"
description: "运行时为异步操作、组件命名和成员发现提供共同基础。追查实例为什么不可见时，先辨明当前是 Kubernetes、文件还是 etcd 发现，再查相应后端。"
weight: -1
---

端点不可见和响应流没有后续内容，是两种不同的等待。

1. 排障从[三段名称](/dynamo/02-runtime-layer/04-component-system/)和[服务发现](/dynamo/02-runtime-layer/06-service-discovery/)入手。用错名称的回显请求可以复现第一种等待。
2. 想看实例失联造成的延迟，读[租约与成员变化](/dynamo/02-runtime-layer/02-distributed-system-basics/)。
3. 想沿 Rust 代码看第二种等待，依次读[异步执行](/dynamo/02-runtime-layer/01-async-programming-basics/)、[双层运行时](/dynamo/02-runtime-layer/03-runtime-design/)和[流水线](/dynamo/02-runtime-layer/05-pipeline-architecture/)。

[上一章 · 系统架构与部署模式导读](/dynamo/01-architecture-overview/readme/) · [下一章 · 推理引擎与 worker 导读](/dynamo/03-llm-inference-layer/readme/)
