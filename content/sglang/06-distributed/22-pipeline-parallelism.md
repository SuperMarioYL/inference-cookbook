---
title: "流水线并行"
weight: 2
description: "在 18 个 GPU 时隙里数出 6 个空位，解释流水线填充、排空与跨段传递。"
---

流水线并行（PP）把连续几层交给同一个阶段处理。假定有 24 层，GPU 0 负责 0–7 层，GPU 1 负责 8–15 层，GPU 2 负责 16–23 层。一个微批 M0 要按这个顺序经过三张卡。GPU 0 把中间激活交给 GPU 1 后，自己就有机会开始另一个微批。

## 流水线怎样填满，又怎样排空

横向读同一张卡是怎样工作和等待的。沿同一个字母向右下看，能追踪该微批依次经过的三个阶段。这里假设三个阶段等时、传输耗时忽略、各微批已经可提交。

{{< timeline >}}
title: 四个微批次依次穿过三个 stage
unit: 时隙
ticks: [0, 1, 2, 3, 4, 5, 6]
tracks:
  - name: GPU 0
    bars: [[0, 1, "M0"], [1, 2, "M1"], [2, 3, "M2"], [3, 4, "M3"]]
  - name: GPU 1
    bars: [[1, 2, "M0"], [2, 3, "M1"], [3, 4, "M2"], [4, 5, "M3"]]
  - name: GPU 2
    bars: [[2, 3, "M0"], [3, 4, "M1"], [4, 5, "M2"], [5, 6, "M3"]]
steps:
  - at: 1
    title: GPU 0 交出 M0
    detail: 如果只发 M0，第二个时隙 GPU 0 就会闲下来。
  - at: 2
    title: M1 接上
    detail: GPU 1 计算 M0，GPU 0 同时计算 M1。
  - at: 3
    title: 三个 stage 都在工作
    detail: 这一格从上到下分别处理 M2、M1、M0。M0 的结果先出来。
  - at: 4
    title: 最后一个微批进入流水线
    detail: GPU 0 完成 M3 后没有新输入，后两级还有工作。
  - at: 6
    title: M3 通过最后一级
    detail: 四个微批共做 12 段前向。填充和排空合计留下 6 个空格，18 格中有 6 格空闲，占三分之一。
{{< /timeline >}}

三段乘六个时隙，共 18 格。四个微批各过三段，共 12 格有效计算，因此空闲比例为 6/18＝1/3。第一列中后两段等输入，最后一列中前两段已经没有工作。把这些空格统称为流水线气泡。

## 怎样减少空格

设 P 个阶段、M 个微批。第一个微批经过 P 个时隙后结束。此后每时隙可以再完成一个，总时隙数是 P＋M−1。在相同的简化条件下，空闲比例为 `(P−1)/(P＋M−1)`。

```python
def idle_fraction(stages, batches):
    total = stages * (stages + batches - 1)
    busy = stages * batches
    return (total - busy) / total

assert idle_fraction(3, 4) == 1/3
assert idle_fraction(3, 8) == 1/5
assert idle_fraction(4, 8) == 3/11
```

把三段模型从 4 个微批改为 8 个，理想空闲比例降到 20%。若某一段层更重，后续微批的完成间隔会被慢段限制。若依赖前一轮生成的 token，下一轮也未必能立刻进入。实际轨迹还要画出激活传输和等待时间。

内存方面，一张卡保存其负责的权重与对应层的 KV。中间激活要看同时在途的微批数、缓冲能否复用和各段传送形状，不能一律按整轮总微批数乘一份激活。

## 同段做 TP，跨段做 PP

另看四卡配置，把 32 层分两段，每段内部做两路张量并行。以下为一种 rank 排布。横向是段内集合通信，纵向是段间传递。

```mermaid
flowchart TD
    subgraph first["第 0 段 · 层 0–15"]
        A["卡 0"] <--> |组内归约| B["卡 1"]
    end
    subgraph second["第 1 段 · 层 16–31"]
        C["卡 2"] <--> |组内归约| D["卡 3"]
    end
    A -->|激活| C
    B -->|激活| D
```

模型支持流水线划分且有四张设备时，可用下例验证两类并行参数。层数与 rank 映射需以所选模型和实际启动日志为准。

```bash
sglang serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 2 --pipeline-parallel-size 2
```

对长上下文，SGLang 还可以把预填充分段后安排不同阶段的工作，参考 [0.5.23 流水线部署](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/pipeline_parallelism.mdx) 与[动态块长初始化](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L1380-L1399)。先记录每段完成时刻，再判断瓶颈来自哪一段。
