---
title: "位置、偏差和融合"
linkTitle: "算法详解"
weight: 5
description: "RoPE 恢复、HKVD 选择、KV 融合算法"
---

用同一份手册 A、B、C、D 和新问题 Q 串起三个问题。

| 处理阶段 | 得到什么 | 下一步由谁使用 |
|---|---|---|
| [对齐新位置](./01-rope-recovery.md) | 与组合输入对应的 K | 注意力打分 |
| [按 V 的偏差选位置](./02-hkvd-selection.md) | 文档位置 B 和后缀 Q 的原下标 1、4 | 查询、残差和位置筛选 |
| [写回后续层](./03-kv-fusion.md) | 更新两行、仍有五个位置的 K 与 V | 本层注意力与下一层的工作输入 |

例子使用单位置问题和四分之一文档预算。原型脚本的实际参数可在[注意力后端](../04-implementation/06-xformers-backend.md)核对。
