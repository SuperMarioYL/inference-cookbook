---
title: "Chunked Prefill"
weight: 2
description: "把 160 个提示位置切成 64、64、32，比较交替调度与混合前向，再测实际输出间隔。"
---

P 带来 160 个新输入位置，D 已在逐步生成。如果整段 P 先占住设备，D 的下一次输出可能要等它处理完。分块预填充给调度器更多次重新决定下一批工作的机会。

## 一条提示怎样分三次处理

假设没有可复用的前缀，每次最多处理 P 的 64 个位置，KV 足够。上方条长代表输入数量，下面记录 D 的推进次数。图中的交替顺序是一种可以安排的情况。

{{< mechanism "sglang-prefill-turns" >}}

| P 的第几块 | 处理的位置，从 0 开始 | 累计已算 | 剩余 | 能否采样 P 首个输出 |
|---|---|---:|---:|---|
| 1 | 0–63 | 64 | 96 | 否 |
| 2 | 64–127 | 128 | 32 | 否 |
| 3 | 128–159 | 160 | 0 | 可以 |

请求行在分块之间需要保留。调度器通过 `chunked_req` 跟踪未完成的部分，新一轮会继续推进它。查看[请求行检查](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L4117-L4127)，新请求已无可用行时，持有原行的分块请求仍可能继续运行。

## 交替执行与混合执行

{{< stateboard >}}
title: "相同的 P 和 D 如何组成不同的批"
rows: ["轮次", "交替执行", "允许混合"]
steps:
  - title: "第一轮"
    detail: "仅 P 的第一块用 64 个输入。若同轮还要处理 D 的一个新位置，设备批合计 65 个位置。"
    cells: [["1", "2", "3"], ["P64", "·", "·"], ["P64＋D", "·", "·"]]
    focus: [[1, 0], [2, 0]]
  - title: "第二轮"
    detail: "左边在两块之间推进 D，右边让第二块和 D 一起执行。"
    cells: [["1", "2", "3"], ["P64", "D", "P64"], ["P64＋D", "P64＋D", "·"]]
    focus: [[1, 1], [2, 1]]
  - title: "第三轮"
    detail: "混合路径已完成 P，交替路径还有 32 个位置。轮数不同不能直接推出毫秒数。"
    cells: [["1", "2", "3"], ["P64", "D", "P64"], ["P64＋D", "P64＋D", "P32＋D"]]
    focus: [[1, 2], [2, 2]]
{{< /stateboard >}}

0.5.23 的[分块初始化](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L1351-L1378)同时检查分块是否启用和混合开关。[真正合批前](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L4375-L4396)还会检查在跑的请求、键值空间、logprobs、输入嵌入和 beam 等限制。打开混合开关并不保证每轮都能混合。

## 调整哪一项，测量哪一项

在同一台已适配 CUDA 的机器上分别启动以下配置。每次只运行一个服务，模型、负载和其余参数保持相同。示例用 2048 做部署候选，前文 64 是便于演算的数字。

```bash
sglang serve Qwen/Qwen3-0.6B --chunked-prefill-size -1
sglang serve Qwen/Qwen3-0.6B --chunked-prefill-size 2048
sglang serve Qwen/Qwen3-0.6B --chunked-prefill-size 2048 --enable-mixed-chunk
```

长请求必须真的超过候选分块长度，也要能放进上下文。让 D 先稳定输出，再在固定时刻送入 P。记录 P 的首 token 延迟、D 的相邻输出时间戳差及全局输出速率。假设 D 的两次增量在 120 ms、180 ms 到达，这一次间隔就是 60 ms。若事件合并多个 token，还需按服务端输出记录区分事件间隔与逐 token 间隔。

先筛掉超过 D 的延迟目标的配置，再在合格项中比较长请求首个输出和吞吐。若所有候选都不满足，保留基线并检查设备和队列。不要只因间隔稳定就无限提高块长。

[参数说明](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/server_arguments.mdx) · [前向模式](/sglang/04-batching-scheduling/16-forward-modes/) · [性能测量](/sglang/08-debugging/28-profiling/)
