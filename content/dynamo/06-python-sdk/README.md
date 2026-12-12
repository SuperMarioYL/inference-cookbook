---
title: "Python 运行时与端点导读"
slug: "readme"
description: "先从 PyO3 理解调用边界，再以一对 echo 服务与客户端理解 endpoint 的注册、查找及释放。要加载模型，直接阅读本章最后的单机示例。"
weight: -1
---

Python 客户端先等服务出现，再发起调用，最后逐项取值。可以单独验证其中任一步。

1. 只调用现成 SDK，先跑[两个终端的回显](/dynamo/06-python-sdk/03-service-decorators/)。
2. 处理超时时，记录[哪一次等待未返回](/dynamo/06-python-sdk/04-dynamo-service-class/)，再核对[异步绑定签名](/dynamo/06-python-sdk/02-pyo3-bindings/)。
3. 研究扩展构建或事件循环时，读[跨语言调用](/dynamo/06-python-sdk/01-rust-python-interop/)。要验证 HTTP 到模型，则按[GPU 单机示例](/dynamo/06-python-sdk/05-cli-tools/)启动服务。

[上一章 · 分布式通信与数据传输导读](/dynamo/05-distributed-communication/readme/) · [下一章 · HTTP 接口与流式响应导读](/dynamo/07-http-api-layer/readme/)
