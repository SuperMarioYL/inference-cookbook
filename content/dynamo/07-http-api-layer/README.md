---
title: "HTTP 接口与流式响应导读"
slug: "readme"
description: "从模型发现、聊天请求到 SSE 流，将客户端可见行为与后端执行对应起来。健康端点、本次输出和中途断开的响应分别能证明不同环节。"
weight: -1
---

先记下最后一次拿到的完整响应。只有进程存活、已能生成和收到部分流这三种情况，排查起点不同。

1. 没有模型时，先检查[HTTP 入口](/dynamo/07-http-api-layer/01-rest-api-basics/)和[模型注册](/dynamo/07-http-api-layer/02-http-server-design/)的关系。
2. 请求在首段之前被拒绝时，核对[请求字段与扩展](/dynamo/07-http-api-layer/03-openai-compatible-api/)及[错误状态](/dynamo/07-http-api-layer/05-error-handling/)。
3. 已经看到一段文字时，从[增量解析](/dynamo/07-http-api-layer/04-streaming-response/)继续查流中错误与主动断开。

[上一章 · Python 运行时与端点导读](/dynamo/06-python-sdk/readme/) · [Dynamo 总目录](/dynamo/readme/)
