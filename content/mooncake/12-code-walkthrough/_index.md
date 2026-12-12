---
title: "从请求和块跟踪源码"
linkTitle: "代码链路分析"
weight: 12
description: >
  跟踪关键代码执行路径,理解请求处理细节
---

| 跟踪对象 | 从哪里读 | 可独立验证的部分 |
|---|---|---|
| 同请求直传 | vLLM v0.30.0 的 [P](/mooncake/12-code-walkthrough/01-prefill-request-trace/) 和 [D](/mooncake/12-code-walkthrough/02-decode-request-trace/) | CPU 上核对块映射与合并 |
| 跨请求复用 | [Store 生命周期](/mooncake/12-code-walkthrough/03-kvcache-lifecycle/) | Mooncake v0.3.14 的对象读写 |
| 网络切片 | [RDMA 完成处理](/mooncake/12-code-walkthrough/04-rdma-transfer-trace/) | CPU 模拟两个结果，真机另查 CQ |
| 前缀覆盖 | [Conductor 查询](/mooncake/12-code-walkthrough/05-conductor-scheduling-trace/) | 先验证空索引，再接事件源 |
