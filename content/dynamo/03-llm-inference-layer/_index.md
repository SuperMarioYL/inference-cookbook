---
title: "LLM 推理层原理"
linkTitle: "LLM 推理层原理"
weight: 3
description: "Dynamo 的 LLM 推理层，包括多引擎抽象、Worker 管理和 Disaggregated Serving 能力"
---

前端选定一名 worker 以后，[引擎仍要给本轮分配预算](/dynamo/03-llm-inference-layer/01-inference-engine-basics/)。如果采用 P/D 分离，D 还有另一种等待，见[目标块何时可读](/dynamo/03-llm-inference-layer/05-disaggregated-serving/)。
