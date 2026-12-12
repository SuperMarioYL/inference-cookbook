---
title: "CacheBlend 常见问题"
description: "用四个文档位置与问题后缀回答 CacheBlend 的常见问题，链接手算、接入排查与质量实验。"
weight: 7
---

## 为什么插入一段话会影响后面的手册？

因果注意力允许手册中的 token 读取它前面的文本。增加材料后，手册的隐藏状态、K 和 V 都可能变化。位置修正可以处理一部分位置编码变化，选择性重算用来补上上下文变化带来的影响。[原理论文](https://arxiv.org/abs/2405.16444v3) · [不使用位置编码的 CPU 反例](../01-introduction/02-problem-definition.md)

## 已经启动缓存进程，为什么只看到了普通前缀命中？

先发两条具有相同长前缀的请求，确认已有缓存能读回。再加入移位文档。如果只在第一组命中，检查服务是否使用 `blend`，推理侧是否装入匹配的 CacheBlend 插件，以及 tokenizer 产生的文档片段是否仍然一致。[MP 接入说明](https://github.com/LMCache/LMCache/blob/v0.5.7.post1/docs/source/mp/operator.rst) · [按现象检查查找与加载](./D-troubleshooting.md)

## 能把原型的重算比例直接用于生产吗？

用自己的模型和检索数据做完整重算对照。较低的比例能减少前向计算，也可能让答案遗漏跨文档信息。分别记录质量、TTFT 和实际命中量。原型的参数入口与现在的独立服务分别见[配置参考](./B-config-reference.md)和[部署指南](../07-advanced/03-deployment-guide.md)。可用[同一条请求的记录表](./E-benchmarks.md)比较质量变化。

## 检查层怎样决定重算位置？

用 A、B、C、D 四个文档位置和一个问题 Q。检查层计算各位置新旧 V 的差值平方和，文档分数依次为 0.1、4.0、0.3、0.2。取一个位置时，B 得分最高。若输入后缀为一个位置，最终下标为 1、4。后者因后缀规则保留。具体分数只表示内部变化，不直接表示答案质量。[对照分数柱图](../05-algorithms/02-hkvd-selection.md#fig-cacheblend-hkvd-bars)
