---
title: "PyTorch"
linkTitle: "PyTorch"
weight: 1
description: "从张量执行追到算子分发、图编译、FSDP 与 AMP 的 PyTorch 源码指南"
---

一行 `torch.mm(a, b)` 会触发张量布局检查、算子分发和设备内核；给函数加上 `torch.compile` 后，Dynamo 还能捕获其中的张量计算，让编译后端优化。这里以 **PyTorch 2.15.0** 为代码阅读基线（2026-11-16 核对），从用户手中的调用一路追到实现。[2.15 发布说明](https://pytorch.org/blog/pytorch-2-15-release-blog/) · [固定源码](https://github.com/pytorch/pytorch/tree/v2.15.0)

| 想回答的问题 | 从哪里开始 | 能观察到什么 |
| --- | --- | --- |
| 只装 wheel 能跑哪些例子 | [开发环境](/pytorch/00-overview/02-build-and-dev-env/) · CPU | 版本、加载路径与梯度 [2,4] |
| 转置会重新排列六个数吗 | [张量视图](/pytorch/01-introduction/01-tensor-basics-tutorial/) · CPU | 步幅互换，底层指针不变 |
| 谁派发计算，谁记录梯度 | [Dispatcher](/pytorch/03-core-modules/07-dispatcher-core/) 和[反向图](/pytorch/02-fundamentals/05-computational-graph/) · CPU | mm 计算的输出与梯度节点 |
| 长度变化时会捕获几张图 | [三次调用](/pytorch/05-advanced-topics/01-compiler-stack-overview/) · CPU | 长度 4、4、8 对应累计 1、1、2 |
| 不同进程如何得到同一梯度 | [双进程 DDP](/pytorch/05-advanced-topics/09-distributed-overview/) · CPU 和 Gloo | 两个进程都得到 1.5 |
| 多卡参数与精度如何管理 | [DDP 和 FSDP](/pytorch/05-advanced-topics/10-ddp-fsdp/) 与 [AMP](/pytorch/05-advanced-topics/12-amp-mixed-precision/) · CUDA 示例 | 分片的生存期、溢出时跳过更新 |

按主题循序阅读，可查看[阅读指南](/pytorch/appendix/01-reading-guide/)。
