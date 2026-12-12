---
title: "实战调试篇"
linkTitle: "实战调试篇"
weight: 8
description: "按请求停住、速度变慢或出现异常，选择需要保存的排查证据。"
---

| 现象 | 应先保留什么 | 入口 |
|---|---|---|
| 一条请求停住 | 请求 ID、进程、最后成功步骤 | [调试与断点](/sglang/08-debugging/27-debugging-guide/) |
| 服务持续在跑但比基线慢 | 同一负载窗口的客户端数据和设备轨迹 | [性能分析](/sglang/08-debugging/28-profiling/) |
| 进程退出、显存不足或长时间排队 | 第一条异常、启动参数与当时的资源余量 | [按阶段排查](/sglang/08-debugging/29-troubleshooting/) |
