---
title: "性能优化篇"
linkTitle: "性能优化篇"
weight: 5
description: "按 CPU 提交、计算图、精度和每轮提交长度定位可优化的开销。"
---

改变一个配置之前，先保存相同请求集的基线和[稳定采样窗口](/sglang/08-debugging/28-profiling/)。

| 哪一段有改进空间 | 观察入口 |
|---|---|
| GPU 在等 CPU 发起下一次操作 | [CUDA Graph 提交与重放](/sglang/05-performance/17-cuda-graph/) |
| 连续算子反复读写中间张量 | [编译和融合](/sglang/05-performance/18-torch-compile/) |
| 权重或缓存占用过大 | [低位量化与误差](/sglang/05-performance/19-quantization/) |
| 输出位置串行依赖明显 | [草稿提议和目标验证](/sglang/05-performance/20-speculative-decoding/) |
