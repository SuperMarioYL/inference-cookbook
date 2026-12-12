---
title: "部署、测量与排障"
description: "从环境、配置和正确读回进入性能对照，发现结果异常时转到对应的排查步骤。"
linkTitle: "工程实践"
weight: 60
sidebar:
  order: 60
---

在[部署矩阵](./01-deployment-guide.md)里先选一套运行环境，然后确认[启动参数和 YAML](./02-configuration-reference.md)分别交给了正确的进程。先做[一冷一热的读回对照](../01-overview/03-quick-start.md)。如果答案与完整重算不符，先[定位读写问题](./04-troubleshooting.md)。只有命中来源和输出都能核对时，才比较[吞吐、延迟与额外占用](./03-performance-tuning.md)。
