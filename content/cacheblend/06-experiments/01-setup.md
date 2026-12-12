---
title: "实验设置"
description: "区分逐题质量实验与扩展的服务请求流，按模型、量化、用卡数、数据集和对照方法解读结果。"
weight: 1
---

论文用 Mistral-7B、Yi-34B 和 Llama-70B 比较重算、前缀缓存与融合。硬件、量化、输入长度和命中条件决定了其中每组数字解释的场景。

## 先分清两种实验

| 实验 | 输入单位 | 记录的结果 |
|---|---|---|
| 逐题质量与首 token 延迟 | 下面四个数据集中的题目或摘要样本 | 按任务计分，比较完整重算、复用与融合的首 token 延迟 |
| 服务吞吐 | 由 MuSiQue 与 2WikiMQA 扩展的检索请求流 | 改变到达率，观察吞吐与首 token 延迟的关系 |

吞吐实验要先让缓存逐渐变热。单题实验中的样本数不能当作服务请求总数。条件来自[论文第 7.1 节](https://arxiv.org/html/2405.16444v3#S7.SS1)。

## 每个模型实际用了几张卡

实验机器有两张 A40。表中最后一列写的是每次运行的用量。

| 模型 | 参数量 | 量化 | GPU 数量 |
|------|--------|------|----------|
| Mistral-7B | 7B | 无 | 1 x A40 |
| Yi-34B | 34B | 8-bit | 1 x A40 |
| Llama-70B | 70B | 8-bit | 2 x A40 |

## 同一台机器上的其他资源

论文在 Runpod 上配置 128 GB 内存和 1 TB NVMe SSD，报告的 SSD 吞吐量为 4.8 GB/s。这是该实验环境中的测量结果，不能直接代入另一台机器上的读取估算。

## 逐题实验的数据集

| 数据集 | 任务类型 | 样本数 | 说明 |
|--------|----------|--------|------|
| 2WikiMQA | 多跳问答 | 200 | 测试多段落推理能力 |
| MuSiQue | 多跳问答 | 150 | 测试多跳推理能力 |
| SAMSum | 文本摘要 | 200 | 测试对话摘要能力 |
| MultiNews | 文本摘要 | 60 | 测试多文档摘要能力 |

**数据处理**：
- 使用 Langchain 将上下文分割成 512-token 的 chunk
- SAMSum 使用原始 200-400 token 的 chunk

## 指标的单位

| 指标 | 应用数据集 | 说明 |
|------|------------|------|
| **F1-Score** | 2WikiMQA, MuSiQue | 基于词重叠计算 |
| **Rouge-L** | SAMSum, MultiNews | 基于最长公共子序列 |
| **TTFT** | 单题与服务实验 | 到第一个 token 的时间，须标明从到达还是首次调度起算 |
| **Throughput** | 扩展请求流 | 记录请求处理速率和对应延迟，勿与输出 token/s 混用 |

## 对照方法

1. **Full KV Recompute**: 不复用任何 KV Cache
2. **Prefix Caching**: 仅复用前缀的 KV Cache（SGLang 实现）
3. **Full KV Reuse**: 复用所有 KV Cache，忽略 Cross-Attention（PromptCache）
4. **MapReduce**: LangChain 的替代 RAG 方法，先摘要后合并
5. **MapRerank**: LangChain 的替代 RAG 方法，独立生成答案后排序

下一步对照[论文图 12 与图 14](./02-results.md)，检查两条曲线是不是取在相同的首 token 延迟处。
