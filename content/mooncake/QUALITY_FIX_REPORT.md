---
weight: 2
title: "Mooncake 版本说明与勘误"
description: "核对 Mooncake v0.3.14 的索引、连接器、进程组与传输参数。"
---

本栏以 [Mooncake v0.3.14](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.14) 为基线。推理框架有独立的发布节奏，连接器源码走读另行固定了 vLLM 版本。

| 容易混淆的地方 | 本栏采用的口径 | 固定版本依据 |
|---|---|---|
| [前缀索引](/mooncake/02-architecture/01-system-architecture/) | Conductor 按事件维护覆盖量，路由器选实例，Master 按 key 查副本 | [Conductor](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/conductor-architecture-design.md)和[对象元数据](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/store/metadata-management.md) |
| [vLLM 两种连接器](/mooncake/08-integration/01-vllm-integration/) | MooncakeConnector 交接同一请求，MooncakeStoreConnector 发布与复用对象 | [vLLM v0.30.0](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py) |
| [进程组适配](/mooncake/07-expert-parallelism/02-mooncake-backend/) | PyTorch 的 MooncakeBackend 入口在 mooncake-pg 项目，EP 内核单独维护 | [PG 绑定](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-pg/torch/src/mooncake_backend.cpp) |
| [经典 TE 参数](/mooncake/09-performance/03-tuning-guide/) | MC_IB_PCI_RELAXED_ORDERING 的配置默认是 1，实际支持另查设备与运行库 | [配置字段](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/include/config.h#L222-L223) |

要复现服务容量变化，先核对[论文实验的对照条件](/mooncake/01-overview/01-introduction/)。完成一次单机读写验证，仍需另外测试跨节点网络和模型端到端效果。
