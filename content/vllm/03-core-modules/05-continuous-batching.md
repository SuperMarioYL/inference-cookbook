---
title: "连续批处理机制"
weight: 5
description: "从 50、100、200 轮三个完成时刻追踪五条请求，区分输出返回、空位复用和实际吞吐。"
---

连续批处理让引擎在相邻两轮之间调整请求集合。一条短请求完成后，新请求可以竞争下一轮的资源。它什么时候返回给客户端，还要看是否流式、是否已经得到可见文本。

## 第 101 轮还有谁在算

设有三个执行位置，A、B、C 从第 1 轮开始，分别还需 50、100、200 个输出。D、E 已就绪，按顺序等待，分别还需 50、40 个输出。每轮每条入选请求生成一个 token，暂不计新请求预填充成本。三个“槽”只用于对照可选名额，不代表物理显存地址。

{{< timeline >}}
title: "固定批次的三个槽位"
unit: "已过轮次"
ticks: [0, 50, 100, 150, 200, 250]
tracks:
  - name: "槽 1"
    bars: [[0, 50, "A"], [200, 250, "D"]]
  - name: "槽 2"
    bars: [[0, 100, "B"], [200, 240, "E"]]
  - name: "槽 3"
    bars: [[0, 200, "C"]]
steps:
  - at: 50
    title: "A 完成"
    detail: "A 可以先返回结果，但这个固定批次要保持到 C 完成才接收新请求。"
  - at: 100
    title: "B 完成"
    detail: "第 101 轮仅有 C 工作。D、E 仍在排队。"
  - at: 200
    title: "C 完成"
    detail: "从第 201 轮起才开始下一批，D 与 E 同时入批。"
  - at: 250
    title: "D 最后完成"
    detail: "五条请求共生成 440 个输出，最后一批在第 250 轮结束。"
{{< /timeline >}}

{{< timeline >}}
title: "相同三槽改为逐轮选批"
unit: "已过轮次"
ticks: [0, 50, 100, 140, 200]
tracks:
  - name: "槽 1"
    bars: [[0, 50, "A"], [50, 100, "D"], [100, 140, "E"]]
  - name: "槽 2"
    bars: [[0, 100, "B"]]
  - name: "槽 3"
    bars: [[0, 200, "C"]]
steps:
  - at: 50
    title: "D 接替 A"
    detail: "第 51 轮起，D 使用原来 A 的名额。"
  - at: 100
    title: "B 与 D 一起结束"
    detail: "D 在第 51 至 100 轮做完 50 次解码。第 101 轮只有 E 和 C，槽 2 空闲。"
  - at: 140
    title: "E 也完成"
    detail: "最后 60 轮只有 C。没有新请求时空位仍然会保留。"
  - at: 200
    title: "全部结束"
    detail: "同样生成 440 个输出，示例提前 50 轮完成。"
{{< /timeline >}}

截至第 200 轮，固定批次使用了 350/600 个位置，逐轮选批用了 440/600 个。每轮执行时间随批量、上下文和设备变化，不能把这个比例直接当成 GPU 利用率或每秒吞吐。可用下面的程序逐轮重放第二张图。

```python
from collections import deque

waiting = deque("ABCDE")
remaining = dict(A=50, B=100, C=200, D=50, E=40)
slots = [None] * 3
rounds = []
while waiting or any(slots):
    for i, request in enumerate(slots):
        if request is None and waiting:
            slots[i] = waiting.popleft()
    rounds.append(tuple(slots))
    for i, request in enumerate(slots):
        if request is not None:
            remaining[request] -= 1
            if remaining[request] == 0:
                slots[i] = None

assert rounds[100] == ("E", None, "C")
assert len(rounds) == 200
assert sum(bool(r) for batch in rounds for r in batch) == 440
```

## 新请求加入还需要多少预算

换成尚未预填充的输入。调度器不仅看请求数，还要看这一轮新增的位置和可用于写 KV 的块。[一次调度](/vllm/03-core-modules/04-scheduler/)会逐个扣除预算。下面两组演算都假定缓存空间足够，调度允许混合执行。

| 总预算 102 | 预填充 | 解码 | 本轮合计 |
|---|---|---|---:|
| 第 1 轮 | A 的 100 个位置 | B、C 各 1 | 102 |
| 第 2 轮 | 新到的 D 取 99 个位置 | A、B、C 各 1 | 102 |

现在让 A 改为 1000 个输入，每轮最多处理它的 256 个位置，总预算为 260。B、C、D 已在解码。E 有一个待处理的提示位置，从第 2 轮入批。

| 轮次 | A 本轮与累计 | B、C、D | E | 总计 |
|---|---|---:|---|---:|
| 1 | 256 → 256 | 3 | 等待 | 259 |
| 2 | 256 → 512 | 3 | 预填充 1 | 260 |
| 3 | 256 → 768 | 3 | 解码 1 | 260 |
| 4 | 232 → 1000 | 3 | 解码 1 | 236 |

A 的最后一段完成后才能采样它的首个输出。把 A 的第一段处理完就计作首 token，会少算三轮。

## 沿着引擎跟一次补位

{{< trace >}}
title: "D 从等待到成为批成员"
actors: ["前端", "核心", "调度器", "执行器"]
steps:
  - from: 0
    to: 1
    label: "送达 D"
    detail: "前端保留返回通道，核心收到 D。"
  - from: 1
    to: 2
    label: "登记 D"
    detail: "D 已在等待集合，前一轮三个名额均被占用。"
  - from: 3
    to: 1
    label: "前轮结果"
    detail: "执行器交回 A、B、C 的输出。"
  - from: 1
    to: 2
    label: "更新请求状态"
    detail: "这是前一轮的结果。调度器根据结果发现 A 已达到结束条件，释放它的引用。"
  - from: 1
    to: 2
    label: "选择下一批"
    detail: "检查 D 的输入预算、并发和可用槽。缺一项就可能需要继续等。"
  - from: 2
    to: 1
    label: "返回调度结果"
    detail: "在首个例子中，D 从第 51 轮起和 B、C 一起推进。"
  - from: 1
    to: 3
    label: "提交执行"
    detail: "worker 按本次调度的输入位置组织一次前向。"
{{< /trace >}}

A 完成时归还的是自己的引用。若它与另一请求共享前两块，仍有引用的块不能被 D 覆盖。如果 D 也有同一前缀，只有当对应整块已经可用、键匹配且没有被重用时才可能省去计算。参见[块池](/vllm/03-core-modules/03-block-pool/)。

## 在服务上怎么验证

对照[普通执行循环](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py#L667-L697)记录请求到达、首次入批、末次入批与完成时刻。固定同一模型、输出上限、到达序列和预热窗口，分别报告完成请求数除以窗口秒数、输出 token 数除以窗口秒数，以及各请求首 token 和后续间隔的分布。当排队增长时，检查每轮已用预算、块不足与抢占次数，再判断约束来自哪一层。
