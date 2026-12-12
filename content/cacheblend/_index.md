---
title: "CacheBlend"
linkTitle: "CacheBlend"
weight: 4
description: "从手册前插入一段检索材料的例子出发，理解 CacheBlend 的复用边界，选择论文复现、原型或部署路线。"
---

同一本手册出现两次。第一次，它排在问题前面。第二次，一段新的检索材料排到了手册前面。手册中的词现在能读到这段材料，直接搬用旧缓存就可能改变答案。CacheBlend 尝试复用仍有用的部分，重新计算受影响较大的位置。

从[两个数字的例子](./01-introduction/02-problem-definition.md)开始。只要能算出手册第一个位置为什么从 1 变为约 2.76，就可以继续看[如何挑位置](./05-algorithms/02-hkvd-selection.md)和[怎样写回原来的格子](./05-algorithms/03-kv-fusion.md)。

| 目的 | 实现与入口 |
|---|---|
| 解释论文里的性能数据 | 先查[实验设置](./06-experiments/01-setup.md)，再对照[基准与负载](./06-experiments/02-results.md) |
| 看研究代码怎样选择和更新 | [作者原型 55ad026](./04-implementation/01-project-structure.md)，使用仓库内的 vllm_blend |
| 部署独立缓存服务 | [LMCache v0.5.7.post1](./07-advanced/03-deployment-guide.md)，另外核对推理端插件 |
