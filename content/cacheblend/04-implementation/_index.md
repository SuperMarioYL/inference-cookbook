---
title: "论文原型的源码实现"
linkTitle: "实现详解"
weight: 4
description: "项目结构、数据结构、状态机、模型实现"
---

从作者固定提交 [55ad026](https://github.com/YaoJiayi/CacheBlend/tree/55ad02675939f783a38d579393527d218a7fd581) 开始。给一次融合前向选三个观察点。

| 位置 | 要观察的值 |
|---|---|
| [脚本与状态容器](./02-data-structures.md) | 收集时 `collect` 开启，组合后各层 `old_kvs` 的行数与输入对齐 |
| [模型循环](./04-llama-model.md) | 检查层的状态是 1，后续层状态是 2 |
| [注意力后端](./06-xformers-backend.md) | `imp_indices` 中哪些来自分数，哪些来自输入后缀 |

想从文件名开始，可读[项目结构](./01-project-structure.md)。独立服务使用[另一套接口](../07-advanced/03-deployment-guide.md)。
