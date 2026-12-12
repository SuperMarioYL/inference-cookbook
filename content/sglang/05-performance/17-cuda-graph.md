---
title: "CUDA Graph"
weight: 1
description: "画出三次 CPU 提交、一次图重放和 GPU 真正空闲的时间，按捕获形状追踪本轮是否使用图。"
---

GPU 执行一次前向需要很多算子。CPU 可以逐个提交，也可以先捕获一段可以重复执行的操作，再通过一次重放请求提交这段工作。CUDA Graph 主要改变提交方式，原本需要计算的结果仍要计算。

## 什么时候能省下一段等待

下面三个算子各用一个时隙，普通提交每次用两个时隙，重放只需一次长度为两个时隙的提交。假设数据已经在缓冲区中，不计捕获成本。纵向读同一列，空白表示该轨没有工作。

{{< timeline >}}
title: "一次图重放提交三个操作"
unit: "时隙"
ticks: [0, 2, 3, 4, 5, 6, 7]
tracks:
  - name: "逐项 CPU"
    bars: [[0, 2, "提交 A"], [2, 4, "提交 B"], [4, 6, "提交 C"]]
  - name: "逐项 GPU"
    bars: [[2, 3, "A"], [4, 5, "B"], [6, 7, "C"]]
  - name: "重放 CPU"
    bars: [[0, 2, "重放"]]
  - name: "重放 GPU"
    bars: [[2, 3, "A"], [3, 4, "B"], [4, 5, "C"]]
steps:
  - at: 2
    title: "两种方式都开始算 A"
    detail: "普通提交还要为 B 和 C 继续工作。图重放已经交出整段计划。"
  - at: 3
    title: "第一处空档"
    detail: "逐项执行的 GPU 在等 B 的提交，重放路径可以接着算 B。"
  - at: 5
    title: "重放路径完成"
    detail: "两行 GPU 都要执行三个算子。重放省去的是等候后续提交的间隙。"
  - at: 7
    title: "逐项路径完成"
    detail: "普通路径共有两个空闲时隙。若算子本身很长，提交可能被计算覆盖，收益会缩小。"
{{< /timeline >}}

假设 50 次调用每次花 10 微秒，设备计算共 2 ms。在所有提交成本都落在关键路径、重放只需 10 微秒的理想情形下，从 2.5 ms 降到 2.01 ms。若这些提交本来就能与设备工作重叠，直接相加会高估节省量。要检查时间线上的设备空档。

## 捕获时保存什么

通常先为一批允许的形状准备长期缓冲，在正式捕获前预热，再保存操作依赖、图实例与输出缓冲。重放时把实际输入和 KV 索引写进已有缓冲，不能把捕获时某一条请求的内容当作下一次请求的数据。

{{< stateboard >}}
title: "固定四行缓冲，换两次输入"
rows: ["缓冲行", "第一次输入", "第二次输入"]
steps:
  - title: "第一次是四条"
    detail: "四行分别对应四条解码请求，图可以复用这组地址。"
    cells: [["0", "1", "2", "3"], ["45", "78", "32", "64"], ["·", "·", "·", "·"]]
    focus: [[1, 0], [1, 1], [1, 2], [1, 3]]
  - title: "下一次只有三条"
    detail: "假定本配置允许把三条补齐到四行。第四行是占位，不对应真实请求。"
    cells: [["0", "1", "2", "3"], ["45", "78", "32", "64"], ["17", "99", "28", "补齐"]]
    focus: [[2, 0], [2, 1], [2, 2]]
  - title: "只取有效输出"
    detail: "读出前三行结果，并按新批次的映射写回。补齐行不能发到客户端。"
    cells: [["0", "1", "2", "3"], ["45", "78", "32", "64"], ["17", "99", "28", "补齐"]]
    focus: [[2, 3]]
{{< /stateboard >}}

当前形状、执行模式、特定的输入覆盖和每请求验证宽度都可能影响资格。查看 [can_run_graph](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L845-L891) 和 [execute](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L1981-L2011)，对齐原始批量和实际选择的图。预填充另有执行路径，见[模型执行器](/sglang/02-core-architecture/08-model-runner/)。

## 在服务上对照

在支持 CUDA 的 0.5.23 环境中分两次启动服务。第一条仅关闭解码图。第二条限制解码图捕获的最大批量。其他选项、启动硬件与压测参数保持一致。

```bash
sglang serve Qwen/Qwen3-0.6B --cuda-graph-backend-decode disabled
SGLANG_LOG_DECODE_GRAPH_KEY=1 sglang serve Qwen/Qwen3-0.6B --cuda-graph-max-bs-decode 16
```

第二条开启了图重放键的诊断日志，确认 `raw_bs`、`key_size` 和模式后，正式计时应关闭额外日志。若要同时关闭预填充图，还需独立设置 `--cuda-graph-backend-prefill disabled`，参见[参数说明](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/server_arguments.mdx)。

记录首批前捕获耗时、常驻显存、有效请求数、补齐行数、实际重放次数。用[同一批请求的时间线](/sglang/08-debugging/28-profiling/)验证 CPU 提交空档是否缩短，再看端到端延迟有无改善。
