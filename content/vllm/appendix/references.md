---
title: "参考资料"
weight: 3
description: "将推理原理、固定版本实现和原实验条件放在同一条阅读路径中。"
---

历史论文适合解释动机和当年的测试场景。查询本栏命令、对象和返回值时，以 vLLM 0.33.0 的实现为准。

## 从问题找到依据

| 主题 | 原始资料 | 在书中核对 |
|---|---|---|
| 变长请求怎样分配 KV | [PagedAttention 论文](https://arxiv.org/abs/2309.06180)与[发布实验](https://vllm.ai/blog/2023-06-20-vllm) | [块表与物理槽](/vllm/03-core-modules/01-paged-attention/)、[0.33.0 块池](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py) |
| 一个查询如何读取其他位置 | [Transformer](https://arxiv.org/abs/1706.03762)、[FlashAttention](https://arxiv.org/abs/2205.14135)、[FlashAttention-2](https://arxiv.org/abs/2307.08691) | [权重演算](/vllm/02-dl-fundamentals/03-attention-mechanism/)、[分块算法](/flashattention/00-overview/overview/) |
| 哪些候选可以提交 | [投机解码](https://arxiv.org/abs/2211.17192)、[EAGLE](https://arxiv.org/abs/2401.15077)、[Medusa](https://arxiv.org/abs/2401.10774) | [通过与提交数量](/vllm/05-advanced-topics/01-speculative-decoding/) |
| 精度与容量如何权衡 | [AWQ](https://arxiv.org/abs/2306.00978)、[GPTQ](https://arxiv.org/abs/2210.17323)、[FP8](https://arxiv.org/abs/2209.05433) | [四位舍入和缩放](/vllm/05-advanced-topics/02-quantization/) |
| 单层和整段如何分到多张卡 | [Megatron-LM](https://arxiv.org/abs/1909.08053)、[GPipe](https://arxiv.org/abs/1811.06965) | [两卡乘法与四卡分组](/vllm/05-advanced-topics/03-distributed-inference/) |

比较性能数字时，至少一起记录模型、精度、设备、输入和输出长度、并发或到达率、基线实现和统计单位。每秒完成的请求数与每秒生成的 token 数不是同一个指标。

## 实现与运行环境

- [0.33.0 架构与进程](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/design/arch_overview.md)
- [0.33.0 混合 KV 管理器](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/design/hybrid_kv_cache_manager.md)
- [0.33.0 自动前缀缓存](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/design/prefix_caching.md)
- [按职责查看源码](/vllm/appendix/code-map/)

- [项目仓库](https://github.com/vllm-project/vllm)、[版本文档](https://docs.vllm.ai/en/v0.33.0/)和[社区讨论](https://discuss.vllm.ai/)分别适合查实现、配置和复现经验。
- 需要补神经网络基础时，参考[动手学深度学习](https://d2l.ai/)或[图解 Transformer](https://jalammar.github.io/illustrated-transformer/)。
- 核对 GPU 术语时可查 [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/)、[cuBLAS](https://docs.nvidia.com/cuda/cublas/) 和 [NCCL](https://docs.nvidia.com/deeplearning/nccl/)。

[返回 vLLM 阅读指南](/vllm/00-overview/overview/)
