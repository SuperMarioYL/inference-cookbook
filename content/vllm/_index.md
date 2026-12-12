---
title: "vLLM"
linkTitle: "vLLM"
weight: 1
description: "第一次使用 vLLM 0.33.0 时，从一条 HTTP 响应追到请求 ID 和共享块。"
---

用一条短请求认清三种标识。先在[服务返回](/vllm/04-code-walkthrough/01-entry-points/)中找到模型名，再用[请求 ID](/vllm/04-code-walkthrough/06-request-lifecycle/)跟踪从排队到首个输出的过程。最后让第二条请求复用同一前缀，观察[物理块号和引用数](/vllm/03-core-modules/03-block-pool/)怎样变化。

如果手边没有 GPU，[阅读指南](/vllm/00-overview/overview/)标出了可以在 CPU 上验证的计算与服务入口。
