---
title: "传输、指标与日志"
description: "用复制事件、指标增量和带请求标识的日志区分提交、实际传输和消费。"
linkTitle: "共享基础设施"
weight: 50
sidebar:
  order: 50
---

遇到一次等待，先沿[传输方向](./01-transport-layer.md)找到设备何时可用，再从[分层计数](./02-metrics-observability.md)核实一个时间窗口内搬过多少字节。要把其中一次任务归给具体请求，再读[按进程和 rank 对齐日志](./03-logging-system.md)。如果三种记录对不上，按[超时排查顺序](./04-infrastructure-debug.md)找第一个缺口。
