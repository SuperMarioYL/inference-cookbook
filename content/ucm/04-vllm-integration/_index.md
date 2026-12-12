---
title: "vLLM 集成"
description: "按正常命中、具体实现、调度与执行证据三步跟踪 vLLM V1 如何接入 UCM。"
linkTitle: "vLLM 集成"
weight: 40
sidebar:
  order: 40
---

先用[一次普通命中](./01-connector-interface.md)建立事件顺序，再查[模型走到哪个实现](./02-ucm-connector.md)，最后对照[调度与执行日志](./06-integration-debug.md)。如果模型同时保留共享 KV 与每个 rank 私有的状态，再单看[混合状态加载](./05-patch-anatomy.md)。移位文档另走 [Blend](./03-blend-connector.md)。
