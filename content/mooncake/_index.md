---
title: "Mooncake"
linkTitle: "Mooncake"
weight: 26
description: "Mooncake v0.3.14 的 KV 直传、共享 Store、前缀索引与部署"
---

Mooncake v0.3.14 提供三种可以分别验证的能力。先确定手里有什么数据、下一步希望谁使用它。

| 想验证什么 | 从哪里开始 |
|---|---|
| Linux CPU 上的两个进程能否交换字节 | [不经过 Store 直写 13 字节](/mooncake/08-integration/03-python-api-overview/)或[通过 Store 读回对象](/mooncake/00-beginner-guide/03-quick-start-tutorial/) |
| 预填充产生的块能否交给解码端 | 对照[两条数据路径](/mooncake/02-architecture/02-request-lifecycle/)，再选择 [vLLM 或 SGLang 的接法](/mooncake/08-integration/) |
| 路由器怎样找到相同前缀 | 查询 [Conductor](/mooncake/02-architecture/03-conductor-scheduler/)，再让执行端确认真实命中 |

[阅读指南](/mooncake/readme/)按对象和请求串起相关源码。[版本说明](/mooncake/quality_fix_report/)区分可安装组件与 [FAST ’25 论文](https://www.usenix.org/conference/fast25/presentation/qin)中的整套 Kimi 服务。
