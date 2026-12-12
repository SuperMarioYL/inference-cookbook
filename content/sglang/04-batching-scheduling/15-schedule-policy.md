---
title: "队列顺序与缓存感知调度"
weight: 3
description: "对照同一组 R1、R2、R3 的到达、命中、优先级和最终入选结果。"
---

等待池里有三条请求。R1 最早到，但它的提示全新。R2、R3 的前缀已经有一部分可以直接使用。先处理谁，与谁最终进得了本轮批次，是两个问题。

## 对照 FCFS 与 LPM

FCFS 按到达先后排序。LPM 优先考虑实际匹配前缀较长的请求。以下例子使用小队列，无额外优先级和临时降权，三条请求分别有 8、132、20 个输入。格子里每条请求始终与自己的命中长度一起移动。

{{< stateboard >}}
title: "同一队列的两种顺序"
rows: ["顺位", "请求", "已命中", "剩余输入"]
steps:
  - title: "按到达顺序"
    detail: "R1 先到，R2 匹配了 32 个位置，R3 匹配了 16 个位置。"
    cells: [["1", "2", "3"], ["R1", "R2", "R3"], ["0", "32", "16"], ["8", "100", "4"]]
    focus: [[1, 0], [1, 1], [1, 2]]
  - title: "按 LPM 排"
    detail: "R2 最靠前，却还有 100 个位置要算。R3 匹配长度较短，剩余输入反而最少。"
    cells: [["1", "2", "3"], ["R2", "R3", "R1"], ["32", "16", "0"], ["100", "4", "8"]]
    focus: [[1, 0], [2, 0], [3, 0]]
  - title: "重新比较"
    detail: "另一次从到达顺序开始，假设只有 R2 的缓存被驱逐。R3 匹配 16 个位置，另两条命中数相同。"
    cells: [["1", "2", "3"], ["R3", "R1", "R2"], ["16", "0", "0"], ["4", "8", "132"]]
    focus: [[1, 0], [2, 0]]
{{< /stateboard >}}

用 Python 只重放按长度比较的部分。队列较大、缓存功能关闭或有额外优先级时，要直接检查服务实际采用的策略。

```python
arrivals = [("R1", 8, 0), ("R2", 132, 32), ("R3", 20, 16)]
lpm = sorted(arrivals, key=lambda row: -row[2])
shortest = sorted(arrivals, key=lambda row: row[1] - row[2])
assert [row[0] for row in lpm] == ["R2", "R3", "R1"]
assert [row[0] for row in shortest] == ["R3", "R1", "R2"]
```

## 排第一为何还不一定执行

若本轮只剩 8 个输入位置，R2 的 100 个位置不能一次完成。准入器可能按分块条件接纳其中一部分，还要核对请求槽、KV 余量和输出预留。不能只按剩余 8 个位置断言它一定入选，也不能假定被跳过后就一定轮到 R3。

| 要观察的区别 | 在哪里确认 |
|---|---|
| 配置的策略与当前有效策略 | [策略选择](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/schedule_policy.py#L304-L315)中，LPM、HRRN 在队列超过[当前阈值 128](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/schedule_policy.py#L137)时转用 FCFS |
| 匹配长度与顺序 | [LPM 排序键](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/schedule_policy.py#L441-L457)还考虑临时降权 |
| 另外两种优化目标 | [dfs-weight 与 shortest-prefill-first](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/schedule_policy.py#L236-L257)分别考虑分支权重与未缓存输入量 |
| 最终交给设备的批次 | [准入结果](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L4306-L4340)中的 can_run_list 和实际选批计划 |

测量时重放同一个到达序列，分别对长提示与短提示记录等待时间。若短请求提前出队，也要检查排在它后面的长请求尾延迟。[回到一次调度](/sglang/02-core-architecture/06-scheduler-deep-dive/)。
