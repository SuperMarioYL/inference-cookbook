---
title: "Inference Cookbook"
description: "中文 LLM 推理手册。从一个张量操作读到注意力内核、请求调度和跨机器的 KV 缓存。"
lead: "模型怎样生成第一个词？下一条请求能沿用多少计算？"
start:
  - question: "第一个 token 从哪里来？"
    page: /vllm/02-dl-fundamentals/05-llm-generation-process
    detail: "把一句话切成模型读取的单位（token），看模型如何选出第一个输出。"
  - question: "哪些计算值得保存？"
    page: /vllm/02-dl-fundamentals/04-kv-cache-concept
    detail: "保留历史位置的键和值（KV），再算一遍下一轮省了几次投影。"
  - question: "多条请求怎样一起跑？"
    page: /vllm/01-introduction/01-why-vllm
    detail: "看短请求结束后哪一轮可以补位，算一算能多处理多少个位置。"
routes:
  - title: "从算子到推理引擎"
    projects:
      - name: PyTorch
        page: /pytorch/00-overview/01-architecture-overview
        detail: "沿着一次张量操作找算子，再看同一段 Python 函数何时需要重新编译。"
      - name: FlashAttention
        page: /flashattention/00-overview/overview
        detail: "手算两个分块的注意力输出，再把中间结果对应到 GPU 内核。"
      - name: vLLM
        page: /vllm/00-overview/overview
        detail: "从服务入口跟踪一个请求，观察调度器怎样分配 KV 块、生成下一个 token。"
      - name: SGLang
        page: /sglang/00-overview/overview
        detail: "发送两条开头相同的请求，看它们如何共享前缀，又在哪里分叉。"
  - title: "当 KV 跨设备移动"
    projects:
      - name: NVIDIA Dynamo
        page: /dynamo/00-overview/overview
        detail: "分别启动 frontend 和 worker，跟踪路由器怎样为请求选择后端。"
      - name: Mooncake
        page: /mooncake/00-beginner-guide/01-what-is-mooncake
        detail: "对照预填充端直传 KV 与读端从 Store 加载 KV 的两条路径。"
      - name: UCM
        page: /ucm/01-overview/01-introduction
        detail: "跟踪两次共享前缀的推理，看缓存块如何写入存储、加载回设备。"
      - name: CacheBlend
        page: /cacheblend/00-overview/overview
        detail: "给一份已缓存的手册换个位置，看哪些计算仍能复用。"
---

## 动手读图

先看位置和时间。

- [把 2 × 3 的张量转置，六个数还在原处](/pytorch/01-introduction/01-tensor-basics-tutorial/#fig-torch-strides)
- [沿时间轴看 A 结束后，D 什么时候补入批次](/vllm/01-introduction/01-why-vllm/#fig-连续批处理让-de-补入空位)

理解缓存后，再追踪需要重算或跨设备传输的部分。

- [比较四个 token 的 KV 偏差，选出重算位置](/cacheblend/05-algorithms/02-hkvd-selection/#fig-cacheblend-hkvd-bars)
- [跟着 KV 从预填充端的源块走到解码端的目标块](/mooncake/12-code-walkthrough/02-decode-request-trace/#fig-mooncake-pd-slots)
