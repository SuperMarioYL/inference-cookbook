---
title: "前置知识"
description: "由一次生成理解 KV 字节数、设备寻址与跨层传输时间。"
linkTitle: "前置知识"
weight: 10
sidebar:
  order: 10
---

先看[三个位置怎样预测第四个](./01-transformer-attention.md)，再算[每个位置的 KV 字节](./02-kv-cache-fundamentals.md)。熟悉张量后可以直接从[逻辑块映射到设备地址](./03-vllm-architecture.md)读起。最后把字节数代入[两层复制的时间轴](./04-memory-hierarchy.md)，判断模型还要等多久。
