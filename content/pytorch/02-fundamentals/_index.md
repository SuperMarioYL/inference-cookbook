---
title: "基础知识"
linkTitle: "基础知识"
weight: 2
description: >
  深入理解 PyTorch 底层机制：TensorImpl、Storage、计算图和自动微分引擎
---

| 问题 | 从例子出发 | 进入源码 |
| --- | --- | --- |
| 转置后仍共享数据 | [六个数的转置](/pytorch/01-introduction/01-tensor-basics-tutorial/) | [TensorImpl](/pytorch/02-fundamentals/01-tensorimpl-deep-dive/) 与 [Storage](/pytorch/02-fundamentals/02-storage-and-allocator/) |
| 两个分支共用输入 | [反向图](/pytorch/02-fundamentals/05-computational-graph/) | [执行器](/pytorch/02-fundamentals/06-engine-execution/) |
| 输入长度改变 | [编译捕获](/pytorch/05-advanced-topics/01-compiler-stack-overview/) | [符号形状](/pytorch/02-fundamentals/07-symbolic-shapes/) |
