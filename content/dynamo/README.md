---
title: "NVIDIA Dynamo 1.6.2 章节目录"
slug: "readme"
description: "从单机服务到分离部署、KV 路由与 Python 客户端。"
weight: -1
---

从你已经看到的最后一个正常结果出发，可以少查一层。下表中的“下一步”对应文中可以独立检查的现象。

| 现场现象 | 先查哪里 | 下一步 |
|---|---|---|
| 不知道一条请求在哪个进程里 | [整体架构](/dynamo/01-architecture-overview/readme/) | 从前端追到执行端及返回连接 |
| worker 已启动但没有实例 | [运行时与服务发现](/dynamo/02-runtime-layer/readme/) | 比较端点全名与两端看到的成员 |
| 已选中实例，迟迟未执行 | [引擎与 worker](/dynamo/03-llm-inference-layer/readme/) | 核对 token 预算与 KV 空间 |
| 路由预测命中，实际重算 | [缓存与路由](/dynamo/04-kv-cache-system/readme/) | 记录索引查询和引擎执行两个时刻 |
| 模型已发现，远端调用失败 | [通信通道](/dynamo/05-distributed-communication/readme/) | 区分 RPC、事件与后端 KV 传输 |
| Python 能拿到 client，读不到首项 | [Python 端点](/dynamo/06-python-sdk/readme/) | 区分实例等待、调用返回和异步取值 |
| HTTP 返回 200，生成中途断开 | [HTTP 与流式响应](/dynamo/07-http-api-layer/readme/) | 找最后一条完整事件和结束原因 |

还未启动服务时，按[实验环境](/dynamo/)选择起点。
