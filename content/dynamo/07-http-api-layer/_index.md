---
title: "HTTP API 层原理"
linkTitle: "HTTP API 层原理"
weight: 7
description: "Dynamo 的 HTTP API 层，提供 OpenAI 兼容的 REST API 接口，支持流式响应和动态模型管理"
---

从[发出第一条聊天请求](/dynamo/07-http-api-layer/01-rest-api-basics/)开始，再读[流式返回与断开](/dynamo/07-http-api-layer/04-streaming-response/)和[错误处理](/dynamo/07-http-api-layer/05-error-handling/)。希望了解服务实现时，沿[模型登记与排空](/dynamo/07-http-api-layer/02-http-server-design/)看同一个前端如何接单和关闭。
