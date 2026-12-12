---
title: "性能与监控"
linkTitle: "性能优化"
weight: 9
description: >
  基准测试、性能监控与系统调优指南
---

[链路基准](/mooncake/09-performance/01-benchmarking/)记录每秒完成多少有效字节。[Store 指标](/mooncake/09-performance/02-monitoring/)观察对象命中、读回耗时和容量。要判断用户是否更快看到首字，还要在相同提示长度、到达率与模型配置下测 TTFT。先定位等待所在的层，再读[调优步骤](/mooncake/09-performance/03-tuning-guide/)。
