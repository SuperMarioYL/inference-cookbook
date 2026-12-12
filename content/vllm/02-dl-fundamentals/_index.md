---
title: "深度学习基础"
linkTitle: "深度学习基础"
weight: 2
description: "从 token ID、向量和矩阵乘法读到注意力、KV 容量与逐轮生成。"
---

| 想搞清的问题 | 可以手算的例子 |
|---|---|
| 整数怎样成为向量 | [查嵌入表的两行](/vllm/02-dl-fundamentals/01-neural-network-basics/) |
| 每一层为什么能接到下一层 | [两条残差和门控前馈](/vllm/02-dl-fundamentals/02-transformer-architecture/) |
| 查询能读取哪些历史 | [四位置的因果掩码](/vllm/02-dl-fundamentals/03-attention-mechanism/) |
| 一个位置要留多少显存 | [32 层模型的 KV](/vllm/02-dl-fundamentals/04-kv-cache-concept/) |
| 第一次前向怎样接到下一次 | [生成到 A、B、C](/vllm/02-dl-fundamentals/05-llm-generation-process/) |
