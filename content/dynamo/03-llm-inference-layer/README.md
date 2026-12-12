---
title: "推理引擎与 worker 导读"
slug: "readme"
description: "前端和后端 worker 之间传递请求与结果。聚合执行可以沿一名 worker 阅读。P/D 分离则需要同时观察两个角色、交接元信息和 KV 数据实际就绪时间。"
weight: -1
---

聚合 worker 能独立完成一次生成。分离部署还要回答 D 在等哪一份状态。

1. 从[本地调度](/dynamo/03-llm-inference-layer/01-inference-engine-basics/)与[vLLM 的块表](/dynamo/03-llm-inference-layer/02-vllm-internals/)开始，算出共享后的空间。
2. 按[镜像中的后端](/dynamo/03-llm-inference-layer/03-multi-engine-abstraction/)对照[进程启动与模型注册](/dynamo/03-llm-inference-layer/04-worker-design/)，沿[请求与输出](/dynamo/03-llm-inference-layer/06-request-processing/)走完聚合链路。
3. 在两池部署中加读[交接时序](/dynamo/03-llm-inference-layer/05-disaggregated-serving/)，再比对传输是否与下一次预填充重叠。

[上一章 · 运行时与服务发现导读](/dynamo/02-runtime-layer/readme/) · [下一章 · KV 缓存与路由导读](/dynamo/04-kv-cache-system/readme/)
