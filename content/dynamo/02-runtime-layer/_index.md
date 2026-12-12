---
title: "运行时层原理"
linkTitle: "运行时层原理"
weight: 2
description: "Dynamo 运行时层的设计与实现，包括 Rust 异步编程、Runtime 双层设计、Component 系统、Pipeline 架构"
---

找不到服务时，先核对[端点全名](/dynamo/02-runtime-layer/04-component-system/)，再检查[实例清单](/dynamo/02-runtime-layer/06-service-discovery/)。如果 client 已经看见实例却读不到输出，请沿[异步流](/dynamo/02-runtime-layer/05-pipeline-architecture/)查看等待与取消。
