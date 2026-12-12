---
title: "Scheduler 怎样选择下一批请求"
weight: 3
description: "同一个 B 请求分别遇到没有请求行、预算不足和获准入批，追到 0.5.23 的实际调用。"
---

B 有四个输入位置，前两个已在设备上。为什么只需再算两个位置，却仍停在等待队列里？本轮可用的请求行、执行预算和未来输出所需的空间都会影响决定。前缀匹配只解决了部分工作量。

## 一轮如何推进

在[普通循环](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L2026-L2056)里，调度器接收新输入，再调用 `get_next_batch_to_run` 取得计划。检查 `plan.batch_to_run` 可以知道本轮是否真有批次要提交。以下先限定普通文本模型、页大小 1、没有专门的优先级抢占或跨轮分块请求。

```mermaid
flowchart TD
    Q["接收输入"] --> R{"有新请求行吗？"}
    R -->|有| P["候选排序与前缀匹配"]
    P --> A{"空间与预算够吗？"}
    A -->|够| B["组装预填充批"]
    R -->|无| D["检查已有解码请求"]
    A -->|未能接纳任何请求| D
```

这里只画新候选如何争取预填充机会。具体还要看运行批、已有分块和混合执行条件。若无工作，调度器还会进入空闲处理。

## 一条候选怎样通过 PrefillAdder

用 B 来追一遍普通文本请求。设页粒度为 1、没有分层缓存或投机，B 的输入是 `[11, 12, 21, 22]`，而此前 A 已留下 `[11, 12, 13, 14]` 的可用前缀。B 排进等待队列时四个输入位置都属于其请求。设备已经有前两个位置的 KV，本轮新增 extend 的候选长度为 2。调度器还要为这两个位置留出本轮预算和可用槽位。

1. 在 `_get_new_batch_prefill_raw` 中，先检查还有没有可分配的请求槽位。随后 `self.policy.calc_priority` 排列等待队列。启用 LPM 时，匹配较长可以让 B 提前。这一步只改变候选顺序。[排序策略与 LPM 例子](/sglang/04-batching-scheduling/15-schedule-policy/)
2. 调度器创建 `PrefillAdder`，传入页大小、树缓存、KV 分配器和预算等状态。对每个候选，`req.init_next_round_input(self.tree_cache)` 得到本轮前缀与待扩输入。启用 HiCache 时，这里还可能因数据预取未就绪而跳过该请求。[设备和主机命中](/sglang/03-memory-cache/10-radix-attention/)
3. `add_one_req` 将新增输入、预估输出需求、页对齐以及相应模型的额外槽位纳入预算。即便 B 只需计算两个输入位置，输出预留或请求槽位约束仍可能阻止准入。源码中 `can_run_list` 才是准备执行的请求集合。返回的 CONTINUE、NO_TOKEN、OTHER 指示调用方是否继续扫描候选，两者不可互换。
4. 已接纳的候选进入 `ScheduleBatch.init_new`。若长输入只能接纳一部分，`new_chunked_req` 会保留跨轮进度。找不到可运行 prefill 批时，普通调度路径可以改为推进已有 decode 请求。[分块输入如何跨轮处理](/sglang/04-batching-scheduling/14-chunked-prefill/)

| 固定 B 的四个输入 | 这次在哪里停 | 能观察到什么 |
|---|---|---|
| 无新的请求行 | [新请求容量检查](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L4117-L4133) | 本次可在排序前退出，不能假定已重查本轮前缀 |
| 有行，新增输入可容纳，但余量不足以预留输出 | [准入核算](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/schedule_policy.py#L1395-L1431) | 查实际剩余量和 can_run_list，B 仍可能未入选 |
| 行、预算、KV 都充足 | [创建调度批](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L4306-L4340) | B 被选入，此时设备侧只需新增两个输入位置 |

上表没有设定所有请求统一的“还剩两格就能运行”规则。比如启用存储预取时，[预取进度检查](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L4240-L4274)还可能在调用准入器前跳过一个候选。

## 两轮工作如何重叠

普通循环先提交再处理本轮结果。重叠循环可以在设备工作时准备另一个批次的独立输入。下面用甲、乙表示两个批次，时间单位为教学时隙。为看清约束，假定乙不依赖甲的输出。

{{< timeline >}}
title: "CPU 如何利用设备执行的空档"
unit: "时隙"
ticks: [0, 1, 2, 3, 4, 5, 6]
tracks:
  - name: "CPU"
    bars: [[0, 1, "备甲"], [1, 2, "备乙"], [3, 4, "收甲"], [5, 6, "收乙"]]
  - name: "GPU"
    bars: [[1, 3, "甲"], [3, 5, "乙"]]
steps:
  - at: 1
    title: "提交甲"
    detail: "设备开始执行甲。CPU 此时可以准备乙的独立部分。"
  - at: 2
    title: "乙准备完成"
    detail: "甲还在执行，乙暂未上设备。"
  - at: 3
    title: "切换到乙"
    detail: "图中从第 3 个刻度开始执行乙，CPU 同时处理甲的结果。"
  - at: 5
    title: "乙也完成"
    detail: "按批次标识核对收到的结果。若乙依赖甲的输出，依赖部分要等数据可用。"
{{< /timeline >}}

在[重叠循环](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L2061)中，相邻两条日志可能指向不同批次。要一起记录 `running_batch`、`last_batch`、本轮提交的批以及本次收取的是哪一批。

## 模型运行和流式输出之间有两次决策

`run_batch` 把本轮工作交给执行侧。`process_batch_result` 根据 `batch.forward_mode` 分发结果。普通 extend 进入 `BatchResultProcessor.process_batch_result_prefill`，decode 则进入 `process_batch_result_decode`。分离式 prefill、prebuilt 与 idle 有各自的分支。把一个分块请求的中间 prefill 当成“已生成首个用户 token”，会把 TTFT 测得过小。[结果处理源码](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler_components/batch_result_processor.py)

结果处理会更新请求的输出、结束状态和资源，并调用 `OutputStreamer.stream_output`。发送端根据请求是否启用流式、是否已经完成、尚未发送的 token 数以及 stream interval 等条件选择要送出的内容。即使 GPU 已完成一步，也可能尚未形成一个客户端可见的文本事件。[流式发送条件](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler_components/output_streamer.py) · [反分词与 HTTP 输出](/sglang/02-core-architecture/07-detokenizer/)

## 一张可以在断点处填写的跟踪表

下表给出以上 B 的教学输入与应观察的分支。工作负载越复杂，越应沿同一个请求标识定位，而非用所有请求的均值替代。

| 观察位置 | 记录的值 | 该值回答的问题 |
|---|---|---|
| 排序前后 | B 在 `waiting_queue` 中的相对位置 | 是否因为优先级而推迟？ |
| 匹配后 | `req.prefix_len`，例中应为 2。主机和设备各命中多少 | 前缀相同是否真的变为设备上可复用的缓存？ |
| 准入完成 | B 是否在 `can_run_list`，是否留下跨轮 chunk | 排序之后是否获得了本轮资源？ |
| 设备工作返回 | `batch.forward_mode`、新增输出 token 和请求是否结束 | 本轮是在补输入、解码，还是收尾？ |
| 发送前 | 已累计但未发送的 token 数、stream interval | 应该等下一轮，还是检查反分词与客户端缓冲？ |

[调度主循环](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L2026) · [队列策略](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/schedule_policy.py#L213) · [批次状态](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/schedule_batch.py)
