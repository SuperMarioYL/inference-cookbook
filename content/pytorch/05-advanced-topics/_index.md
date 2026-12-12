---
title: "高级主题"
linkTitle: "高级主题"
weight: 5
description: >
  掌握编译器栈（FX、Dynamo、Inductor）、分布式训练和 CUDA 优化
---

| 目标 | 入口 | 环境 |
| --- | --- | --- |
| 看图何时被复用 | [三次调用](/pytorch/05-advanced-topics/01-compiler-stack-overview/) | CPU |
| 验证梯度平均 | [两个进程](/pytorch/05-advanced-topics/09-distributed-overview/) | CPU 和 Gloo |
| 比较分片与复制 | [FSDP 与 DDP](/pytorch/05-advanced-topics/10-ddp-fsdp/) | 手算或多 GPU |
| 追踪显存去向 | [分配与缓存](/pytorch/05-advanced-topics/11-cuda-memory-tutorial/) | CUDA |
| 识别溢出跳步 | [混合精度](/pytorch/05-advanced-topics/12-amp-mixed-precision/) | CPU 可查类型，CUDA 跟踪缩放 |
