---
title: "稀疏注意力与模型增强"
description: "按减少读取、复用位移文档和改变位置关系三个问题选择算法与验证方法。"
linkTitle: "稀疏注意力"
weight: 30
sidebar:
  order: 30
---

先分清希望改变的是哪些数据。

| 问题 | 建议入口 |
|---|---|
| 一次解码读取的历史太多 | 从[四个位置的取舍](./01-sparse-fundamentals.md)到 [ESA](./03-esa-algorithm.md)、[设备侧检索](./05-gsa-on-device.md)或[跨步检索](./06-kvstar-multistep.md) |
| 手册出现在不同的上文之后 | 看[如何校正旧位置和处理新上下文](./07-blend-algorithm.md) |
| 要改变远距离的相对位置关系 | 看 [ReRoPE 的距离边界](./08-rerope.md) |

具体能否运行还要看[模型、芯片与引擎版本表](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/docs/source/user-guide/support-matrix/support_matrix.md)。先确认组合，再按[稀疏调试步骤](./09-sparse-debug.md)检查实际读到的块与输出。
