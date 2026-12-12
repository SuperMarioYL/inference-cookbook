---
title: "批处理与调度篇"
linkTitle: "批处理与调度篇"
weight: 4
description: "把等待顺序、入批条件、跨轮处理和设备前向模式分开观察。"
---

| 调度问题 | 读者可核对的结果 |
|---|---|
| 哪个请求先释放名额 | [五条请求在第 5 轮的批成员](/sglang/04-batching-scheduling/13-continuous-batching/) |
| 一段长提示要占几轮 | [160 个位置的切分与混合执行](/sglang/04-batching-scheduling/14-chunked-prefill/) |
| 排在队首为何没入批 | [同一组请求的两种排序](/sglang/04-batching-scheduling/15-schedule-policy/)与[准入条件](/sglang/02-core-architecture/06-scheduler-deep-dive/) |
| 设备这轮在做什么 | [从输入数组判断前向模式](/sglang/04-batching-scheduling/16-forward-modes/) |
