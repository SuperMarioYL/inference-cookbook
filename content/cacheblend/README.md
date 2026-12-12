---
weight: 1
title: "CacheBlend 阅读指南"
description: "按换序算例、原型索引、论文评测和 LMCache 检索故障选择适当的实现及验证入口。"
---

## 从一个问题找到相应版本

| 你在找什么 | 首个入口 | 接着看 |
|---|---|---|
| 为什么同一份文档也会算出不同的值 | [换序对照](./01-introduction/02-problem-definition.md) | [高偏差位置](./02-theory/01-core-concepts.md) |
| 原型里的一个下标从哪里来 | [作者原型的选择](./05-algorithms/02-hkvd-selection.md) | [沿同一下标对齐三组张量](./05-algorithms/03-kv-fusion.md) |
| 哪些数字来自论文 | [实验设置](./06-experiments/01-setup.md) | [怎样比较相同首字延迟下的吞吐](./06-experiments/02-results.md) |
| 服务已连接却没有非前缀命中 | [LMCache 的部署入口](./07-advanced/03-deployment-guide.md) | [从模板与区间开始排查](./appendix/D-troubleshooting.md) |

要在不同实现之间切换，先看[源码索引](./appendix/A-code-index.md)。原型中模型对象持有的字段，和独立服务的配置项分别由不同代码读取。
