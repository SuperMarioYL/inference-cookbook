---
title: "进阶主题"
linkTitle: "进阶主题"
weight: 5
description: "由解码速度、显存容量和跨卡通信选择可验证的优化方向。"
---

| 现象 | 阅读入口 | 比较优化前后 |
|---|---|---|
| 低并发时每个新输出都等一次前向 | [投机解码](/vllm/05-advanced-topics/01-speculative-decoding/) | 每轮提交数与提议、验证总耗时 |
| 权重或长上下文挤占显存 | [量化](/vllm/05-advanced-topics/02-quantization/) | 常驻量、任务质量与实际执行时间 |
| 模型需要跨设备放置 | [分布式推理](/vllm/05-advanced-topics/03-distributed-inference/) | 每卡的持有量、传输与同步等待 |
