---
title: "NVIDIA Dynamo 1.6.2 阅读指南"
slug: "overview"
weight: 0
description: "核对运行时镜像，区分 CPU 端点、单机生成、双卡交接三个验证环境。"
---

Dynamo 在多个推理 worker 前面提供统一服务入口。运行时发现可用实例，路由器选择目标，推理后端执行模型。本文以 **1.6.2** 为基线。该版本官方 CUDA 13 镜像分别采用 vLLM **0.31.0** 或 SGLang **0.5.21**。复现集成示例时，应使用 Dynamo 对应后端的镜像。独立项目栏目的新版有各自的接口与依赖。

| 起点 | 运行条件 | 验证边界 |
|---|---|---|
| [两进程 echo](/dynamo/06-python-sdk/03-service-decorators/) | Linux CPU，安装对应运行时 | 能拿到字符串，尚未验证模型 |
| [单机 frontend 和 worker](/dynamo/06-python-sdk/05-cli-tools/) | Linux、可用 GPU、同一发现目录 | 能列出模型并完成一次生成 |
| [分离服务](/dynamo/03-llm-inference-layer/05-disaggregated-serving/) | 示例使用双 GPU 与匹配的连接器 | 用同一请求追踪 P、传输与 D |

回显成功以后，可以从[三个通信平面](/dynamo/05-distributed-communication/02-three-plane-architecture/)理解为什么两个进程会看见彼此。生成成功后，再比较[两个候选实例](/dynamo/04-kv-cache-system/03-kv-aware-router/)的排队与缓存重叠。后者需要实际有多个可用候选。

集群部署还需要核对 Operator、资源定义、模型存储和设备网络。单机一次正确响应可以验证 HTTP 到执行后端的路径。P/D 实际传输能力与多节点表现需要在目标环境测量。

[单机快速开始](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/cli/getting-started/quickstart.mdx) · [镜像实际依赖](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/container/context.yaml) · [系统架构](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md)
