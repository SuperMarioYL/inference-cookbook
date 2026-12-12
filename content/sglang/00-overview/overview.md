---
title: "SGLang 0.5.23 阅读指南"
slug: "overview"
weight: 0
description: "按服务启动、请求跟踪、缓存命中和性能排查选择 SGLang 0.5.23 的阅读路径。"
---

本栏以 **SGLang 0.5.23** 普通文本生成路径为主。同一份提示让两个服务后端执行，进程、图捕获和缓存组织可能不同。先保存下面三份记录，阅读源码时就能核对自己的路径。

| 记录 | 如何取得 | 可用来回答 |
|---|---|---|
| 模型、设备、版本与完整启动参数 | 启动日志和模型列表 | 是 CUDA、MLX 还是其他后端 |
| 输入 ID 与请求标识 | 聊天模板处理和分词之后，记录内部 rid | 哪个请求进入了哪一批 |
| 匹配长度与实际新增位置 | 前缀树结果与本轮批次 | 一段相同文字到底省了多少工作 |

| 读者问题 | 从哪里开始 |
|---|---|
| 如何启动并请求一个服务？ | [单卡服务与验证请求](/sglang/01-getting-started/02-quick-start/) |
| 一条请求由谁接手？ | [从输入 token 到响应](/sglang/02-core-architecture/04-request-lifecycle/) |
| 第二个请求能省下哪部分计算？ | [前缀树匹配与 HiCache](/sglang/03-memory-cache/10-radix-attention/) |
| 内存不够时先回收谁？ | [驱逐候选与请求锁](/sglang/03-memory-cache/12-eviction-policy/) |
| 为什么有空闲 GPU 却仍在排队？ | [每一轮如何选择批次](/sglang/02-core-architecture/06-scheduler-deep-dive/) |

没有 GPU 时可从[前缀比较](/sglang/03-memory-cache/10-radix-attention/)、[两行索引](/sglang/03-memory-cache/11-memory-pool/)和[三个字节的解码](/sglang/02-core-architecture/07-detokenizer/)开始，均有不依赖模型权重的练习。要查看全部章节，打开[章节目录](/sglang/readme/)。

[上游快速开始](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/get-started/quickstart.mdx) · [服务参数](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/server_arguments.mdx)
