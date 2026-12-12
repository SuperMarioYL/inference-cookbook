---
title: "张量并行"
weight: 1
description: "用两张卡复原一次线性投影，理解列切、行切、KV 头复制及通信时机。"
---

张量并行（TP）让几个进程共同执行同一层。每个进程通常负责一张 GPU，在所属通信组里有一个编号 rank。判断通信内容时，先看每张卡算出的究竟是输出的不同分量，还是同一分量的部分和。

## 一次矩阵乘如何拆开

输入 x=[2,3]，两列权重分别为 [4,5] 和 [1,2]。结果有两项，第一项为 2×4＋3×5＝23，第二项为 2×1＋3×2＝8。

| 分工 | rank 0 的结果 | rank 1 的结果 | 怎样还原 |
|---|---|---|---|
| 列切，输入两边相同 | 第一列 23 | 第二列 8 | 按列拼成 [23,8] |
| 行切，每卡拿一个输入分量 | [8,2] | [15,6] | 按元素相加为 [23,8] |

列切后若下一层正好需要分片输入，可保留各卡结果。若每卡都需要完整向量，才做一次收集。[ColumnParallelLinear](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/linear.py#L618-L638)中可观察 `gather_output`。下图单独放大行切结果的第一项。

{{< stateboard >}}
title: 行并行的两个局部和
rows: ["rank 0", "rank 1", "完整输出"]
steps:
  - title: "切开输入维度"
    detail: "演算 y=x·w，x=[2,3]、w=[4,5]。两卡各持有一个输入维度的权重。"
    cells: [["2×4"], ["3×5"], ["·"]]
    focus: [[0, 0], [1, 0]]
  - title: "各自计算"
    detail: "rank 0 得到 8，rank 1 得到 15，每个结果只覆盖本地维度。"
    cells: [["8"], ["15"], ["·"]]
    focus: [[0, 0], [1, 0]]
  - title: "组内求和"
    detail: "all-reduce 把局部贡献相加，两个 rank 均获得 23，等于单卡按 [2,3] 和 [4,5] 求得的点积。"
    cells: [["23"], ["23"], ["23"]]
    focus: [[0, 0], [1, 0], [2, 0]]
{{< /stateboard >}}

行切完成后，若整个组都需要完整和，AllReduce 会让各卡得到相同结果。SGLang [行并行的实际归约分支](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/linear.py#L1799-L1825)还检查通信组、是否跳过归约以及后续是否改用其他集合操作。

## 注意力怎样切头

设有 8 个查询头和 4 个 KV 头，普通注意力组使用 TP=2。卡 0 取 Q0–Q3 与 KV0、KV1，卡 1 取 Q4–Q7 与 KV2、KV3。每卡先完成本组注意力，再进入输出投影，对同一输出的局部贡献求和。

真要估算每卡 KV，不能永远拿 KV 头数除以卡数。沿 [QKVParallelLinear 的分片逻辑](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/linear.py#L1134-L1148)观察一组整除的例子。假定 KV 并行组和 TP 组相同。

| TP 规模 | 每卡查询头 | 每卡 KV 头 | 同一个 KV 头有几份 |
|---:|---:|---:|---:|
| 2 | 4 | 2 | 1 |
| 4 | 2 | 1 | 1 |
| 8 | 1 | 1 | 2 |

从四卡扩到八卡，每卡仍须保留一个 KV 头。总权重降低的比例无法直接套到 KV 池。

## 通信能与计算重叠吗

{{< timeline >}}
title: "一份输出何时能交给下层"
unit: "时隙"
ticks: [0, 2, 3, 4, 6]
tracks:
  - name: "本批"
    bars: [[0, 2, "局部积"], [4, 6, "下一层"]]
  - name: "通信"
    bars: [[2, 4, "求和"]]
  - name: "独立任务"
    bars: [[2, 3, "准备"]]
steps:
  - at: 2
    title: "进入集合通信"
    detail: "这一层局部积已经就绪。假设下层必须读取完整输出。"
  - at: 3
    title: "可重叠的部分"
    detail: "另一批独立的输入准备已完成，本批的归约还在继续。"
  - at: 4
    title: "收到全组的和"
    detail: "依赖完整输出的计算从此时开始。能否重叠要先查数据依赖。"
  - at: 6
    title: "下层完成"
    detail: "比较不同部署要同时看通信时长与设备真正等待的部分。"
{{< /timeline >}}

## 选择并行规模

先算各候选下每卡的权重、KV 头、工作区和图池占用，排除不满足容量或整除条件的组合。再记录拓扑与通信时间，最后对照相同请求轨迹的吞吐和尾部延迟。70B 模型按 FP16 裸权重约 140 GB，两卡理想平分仍约 70 GB 每卡，不能忽略其余分配。

以下用较小的模型演示两卡启动，要求模型与后端支持相应分片且两张设备可见。

```bash
CUDA_VISIBLE_DEVICES=0,1 sglang serve Qwen/Qwen3-0.6B --tensor-parallel-size 2
```

用[同一条短请求](/sglang/01-getting-started/02-quick-start/)检查结果和两卡日志。先排除模型、模板、随机采样差异，再判断多卡执行是否改变输出。若主要成本来自跨机的逐层归约，可比较[按层划段](/sglang/06-distributed/22-pipeline-parallelism/)。[0.5.23 并行参数](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/server_arguments.mdx)
