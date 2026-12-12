---
title: "框架集成"
linkTitle: "框架集成"
weight: 8
description: >
  与 vLLM、SGLang 等主流推理框架的集成方案
---

| 目标 | vLLM | SGLang |
|---|---|---|
| 同一请求从 P 交给 D | [MooncakeConnector](/mooncake/08-integration/01-vllm-integration/) | [分离服务](/mooncake/08-integration/02-sglang-integration/) |
| 多个请求共享前缀 | [MooncakeStoreConnector](/mooncake/08-integration/01-vllm-integration/) | [HiCache L3](/mooncake/08-integration/02-sglang-integration/) |

如果引擎还没启动，先在 [Python 例子](/mooncake/08-integration/03-python-api-overview/)里分别验证对象与裸地址，确认需要的是哪条通路。
