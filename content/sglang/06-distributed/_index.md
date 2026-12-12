---
title: "分布式与并行篇"
linkTitle: "分布式与并行篇"
weight: 6
description: "比较层内矩阵、整段模型和不同专家在多卡间的分工。"
---

| 怎么拆 | 跨设备交换的对象 | 先做的练习 |
|---|---|---|
| 张量并行 | 输出分片或局部和 | [两卡还原 23](/sglang/06-distributed/21-tensor-parallelism/) |
| 流水线并行 | 相邻阶段的中间结果 | [数出六个空闲时隙](/sglang/06-distributed/22-pipeline-parallelism/) |
| 专家并行 | 被路由的 token 表示和专家结果 | [两条输入交换后回到原位](/sglang/06-distributed/23-expert-parallelism/) |

实际部署可能组合多种并行。分析一次等待前，先分清消息属于哪一组设备。
