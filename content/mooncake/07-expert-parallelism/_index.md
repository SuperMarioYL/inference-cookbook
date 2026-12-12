---
title: "专家并行与 Process Group"
linkTitle: "Expert Parallelism"
weight: 7
description: >
  MoE 模型 Expert 并行化支持
---

看一个 token 怎样送到多个专家，读[专家路由](/mooncake/07-expert-parallelism/01-overview/)。从 PyTorch 的集合通信或发送接收调用进入，读[进程组适配](/mooncake/07-expert-parallelism/02-mooncake-backend/)。追踪 GPU 怎样构造发出的数据，则从[一条消息的字节布局](/mooncake/07-expert-parallelism/03-ibgda-kernel/)开始。
