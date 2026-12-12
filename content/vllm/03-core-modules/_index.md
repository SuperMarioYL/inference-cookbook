---
title: "核心模块详解"
linkTitle: "核心模块详解"
weight: 3
description: "追踪存储位置、前缀命中、块引用、单轮预算与逐轮补位。"
---

先用[分页寻址](/vllm/03-core-modules/01-paged-attention/)把位置 35 换成槽 131，再读[管理器](/vllm/03-core-modules/02-kv-cache-manager/)为什么只复用整块。[块池](/vllm/03-core-modules/03-block-pool/)决定命中后谁能继续使用这块空间。

如果遇到请求迟迟没有执行，直接看[单轮预算](/vllm/03-core-modules/04-scheduler/)与[连续批处理](/vllm/03-core-modules/05-continuous-batching/)。前者解释本轮能不能分到位置，后者对照不同轮次谁能进入批次。
