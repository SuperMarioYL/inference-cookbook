---
title: "NVIDIA Dynamo"
linkTitle: "Dynamo"
weight: 3
description: "NVIDIA Dynamo 的服务发现、KV 感知路由与后端部署。"
---

Dynamo 在用户的 HTTP 请求和执行模型的 worker 之间完成服务发现、路由和结果转发。先按手边的环境选一个能观察结果的入口。本栏跟踪 1.6.2。

| 有什么条件 | 第一个实验 | 成功时能确认什么 |
|---|---|---|
| Linux CPU，两个进程 | [字符串回显](/dynamo/06-python-sdk/03-service-decorators/) | 端点可发现，消息能往返 |
| Linux GPU，匹配的运行时镜像 | [启动模型](/dynamo/06-python-sdk/05-cli-tools/) | 模型注册且能返回生成结果 |
| 可分给两个角色的设备与网络 | [P/D 交接](/dynamo/03-llm-inference-layer/05-disaggregated-serving/) | 还要核对两端的交接描述和实际传输 |

若服务已经运行，可按[现象查章节](/dynamo/readme/)。如果准备阅读源码，请先看[镜像与后端版本](/dynamo/00-overview/overview/)。
