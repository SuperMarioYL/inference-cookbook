---
title: "代码链路追踪"
linkTitle: "代码链路追踪"
weight: 5
description: >
  前向/反向调用链追踪与调试指南
---

| 遇到的现象 | 保留的信息 | 阅读入口 |
| --- | --- | --- |
| 前向没进入预期内核 | 导入路径、形状、设备 | [前向分发](/flashattention/05-code-walkthrough/01-forward-call-trace/) |
| 输出一致，输入梯度不一致 | dO、头数和掩码 | [反向缓冲](/flashattention/05-code-walkthrough/02-backward-call-trace/) |
| 不等长或低精度下出错 | 最小 QKV 与参考输出 | [调试判据](/flashattention/05-code-walkthrough/03-debug-guide/) |
| 仅耗时不符 | 冷启动与热态的计时边界 | [性能测试](/flashattention/07-usage-tutorial/04-benchmarking/) |
