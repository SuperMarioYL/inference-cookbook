---
title: "核心算法"
linkTitle: "核心算法"
weight: 2
description: >
  Online Softmax、分块策略与前向/反向传递算法
---

先用[在线 softmax](/flashattention/02-core-algorithm/01-online-softmax/) 手算校正因子，再用[分块策略](/flashattention/02-core-algorithm/02-tiling-strategy/)确定哪些块要处理。前两步只需要纸笔。

接下来以 FA3 的 Hopper 实现为例。[前向](/flashattention/02-core-algorithm/03-forward-pass/) 跟踪共享缓冲何时能覆盖，[反向](/flashattention/02-core-algorithm/04-backward-pass/) 解释为什么需要保留每行 LSE。LSE 即各分数取指数、求和后再取对数的值。
