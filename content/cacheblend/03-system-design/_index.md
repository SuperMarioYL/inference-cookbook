---
title: "论文的缓存与加载设计"
linkTitle: "系统设计"
weight: 3
description: "整体架构、Loading Controller、KV Cache Store、Pipeline 优化"
---

[论文的三个角色](./01-architecture.md)解释系统需要哪些能力。复现[作者原型](../04-implementation/01-project-structure.md)时，请按行为查找对应代码。

| 论文角色 | 原型中能直接看到什么 | 哪部分要另做实验 |
|---|---|---|
| 加载控制器 | 模型对象保存重算比例和检查层 | [根据真实读取速度选比例](./02-loading-controller.md) |
| KV 存储 | 脚本收集并拼接各层张量 | [按文档查找、读取和驱逐](./03-kv-cache-store.md) |
| 融合器 | 注意力后端挑位置、合并新旧值 | [不同层的读取与计算重叠](./04-pipeline-optimization.md) |

脚本用预先收集的张量演示数据依赖。若研究独立服务，还要检查[匹配与回填接口](../07-advanced/03-deployment-guide.md)。
