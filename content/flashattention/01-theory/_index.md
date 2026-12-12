---
title: "理论基础"
linkTitle: "理论基础"
weight: 1
description: >
  Attention 机制的数学推导与 IO-Awareness 分析
---

[标准注意力](/flashattention/01-theory/01-standard-attention/) 从 1∶3 的相对权重算出一行输出 5。[IO 分析](/flashattention/01-theory/02-io-awareness/) 分开计算一张矩阵的容量与多次读写的流量。[分块理论](/flashattention/01-theory/03-flash-attention-theory/) 再追问，若后半行出现更高的分数，前半行的贡献应怎样改？

各篇选择的数字服务于不同问题。要连续跟一组分数，从[两块数据的详细手算](/flashattention/02-core-algorithm/01-online-softmax/)开始。
