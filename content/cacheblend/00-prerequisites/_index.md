---
title: "前置知识"
linkTitle: "前置知识"
weight: 1
description: "Transformer 架构、注意力机制、LLM 推理、KV Cache 基础"
---

用三道题判断哪些内容可以跳过。

1. 手册 M 前面插入 R，M 的第一个词能读到谁？不确定时先看[解码层](./01-transformer-architecture.md)和[因果掩码](./02-attention-mechanism.md)。
2. 已经采样出第一个词，它的 KV 是否也已经写入？沿[生成的两步](./03-llm-inference.md)核对。
3. 32 层、8 个 KV 头、每头 128 维、FP16 的一个位置占多大？先算，再看[容量表](./04-kv-cache-fundamentals.md)。

三问都能回答时，直接读[同一份手册为什么会算出不同的值](../01-introduction/02-problem-definition.md)。
