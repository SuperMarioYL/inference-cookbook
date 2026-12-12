---
title: "TokenizerManager"
weight: 2
description: "跟着 R7 和 R8 的状态表，观察分词、异步等待、流式返回和取消为何可以各自推进。"
---

两条 HTTP 请求进入同一个批次，R8 先有结果。前端如何保证它不会唤醒 R7 的连接？在 SGLang 0.5.23，TokenizerManager 还持有一张以请求标识 `rid` 为键的表。每条请求有自己的待取输出和等待事件。

## 先找到那一行状态

[ReqState 定义](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L268-L287)包括待取输出 `out_list`、完成标记 `finished`、异步事件 `event` 与原始输入。`dispatched` 记录投递进度，`abort_sent` 用来识别已经发出的取消。事件只负责通知，具体结果还得从该请求的数据里取。

{{< stateboard >}}
title: "两个请求分别等待自己的结果"
rows: ["请求", "待取结果", "等待者"]
steps:
  - title: "同时登记"
    detail: "前端为 R7 与 R8 分别建立状态。两个输出列表起初都为空。"
    cells: [["R7", "R8"], ["·", "·"], ["等待", "等待"]]
    focus: [[0, 0], [0, 1]]
  - title: "先返回 R8"
    detail: "收到的结果只包含 R8，接收方按 rid 把增量交给 R8 的等待者。"
    cells: [["R7", "R8"], ["·", "第一段"], ["等待", "已唤醒"]]
    focus: [[1, 1], [2, 1]]
  - title: "消费增量"
    detail: "R8 取走可用内容后继续等待。R7 没有读到任何一段 R8 的输出。"
    cells: [["R7", "R8"], ["·", "·"], ["等待", "等待"]]
    focus: [[1, 1], [2, 1]]
  - title: "R7 先结束"
    detail: "R7 的终止结果已交给它自己的输出通道。R8 仍然可以接收下一批。"
    cells: [["R7", "R8"], ["·", "·"], ["已结束", "等待"]]
    focus: [[2, 0]]
{{< /stateboard >}}

下面用标准库模拟两条通道。它只演示状态隔离和通知，省去服务端的批量合并、流式缓冲及结束处理。

```python
import asyncio
from dataclasses import dataclass, field

@dataclass
class Inbox:
    pending: list[str] = field(default_factory=list)
    ready: asyncio.Event = field(default_factory=asyncio.Event)

async def demo():
    states = {rid: Inbox() for rid in ["R7", "R8"]}
    receiver = states["R8"]
    receiver.pending.append("第一段")
    receiver.ready.set()
    await receiver.ready.wait()
    assert not states["R7"].ready.is_set()
    assert states["R7"].pending == []
    assert receiver.pending.pop(0) == "第一段"
    receiver.ready.clear()
    print("R7 仍在等，R8 已读完这一段")

asyncio.run(demo())
```

`default_factory` 为每个对象创建新的列表和事件。若在 notebook 的事件循环中实验，最后一行用 `await demo()`。

## 从输入走到等待者

启动时，服务准备模型配置、分词器或多模态处理器、与调度器和反分词器之间的通信通道。运行时，前端的接收循环与每条连接的等待逻辑分开。这样一条连接的等待不会让前端停止接收下一条请求。

| 源码位置 | 调试时要看什么 |
|---|---|
| [generate_request](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L895-L961) | 输入如何规范化，何时登记请求，是否处于暂停或更新权重的阶段 |
| [_tokenize_texts](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L1020-L1070) | 输入是一个字符串、一组文本还是成对文本，是否配置了异步分词 |
| [_send_one_request](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L1769) | 交给调度器的 ID、输入长度和采样参数 |
| [_wait_one_response](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L1936) | 当前协程持有哪一条 ReqState |
| [handle_loop](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L2465-L2503) | 收到的批次包含哪些 rid |
| [分发输出与通知](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L2774-L2787) | 增量何时放入列表，何时通知等待者 |

批量分词是合并输入处理。批量响应则决定怎样收取结果。这两个选择可以分开理解。同一组 R7、R8，若调用方要求收齐，先完成的 R8 可以暂存在聚合结果里。流式路径能先交付已经就绪的一项。对照[批请求的等待分支](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L2196-L2237)，注意何时出现 `FIRST_COMPLETED`。

## 客户端断开以后

{{< trace >}}
title: "断开的 R7 怎样退出"
actors: ["客户端", "分词管理器", "调度器"]
steps:
  - from: 0
    to: 1
    label: "关闭连接"
    detail: "假设 R7 已经投递给调度器，前端检测到连接断开。"
  - from: 1
    to: 1
    label: "检查请求状态"
    detail: "确认请求仍在登记表中，检查是否已经发送过取消。"
  - from: 1
    to: 2
    label: "投递 AbortReq"
    detail: "前端发出带 R7 标识的取消消息。调用返回并不表示远端资源已经释放。"
  - from: 2
    to: 2
    label: "按当前状态处理"
    detail: "调度端可能仍在排队，也可能已经执行。观察目标请求能否继续进入后续批次。"
  - from: 2
    to: 1
    label: "终止结果"
    detail: "图示取消先被处理的路径。若正常完成更早到达，前端也可能已经移除 R7。"
{{< /trace >}}

[abort_request](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L2241-L2265)负责投递，不会在方法结尾直接删除所有等待状态。[取消回报处理](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L3578-L3595)也要面对同一请求已正常结束的情况。要核对资源，分别观察前端登记表和调度端的请求行，不能用一个连接的关闭时刻代替两处清理。

若多条连接同时停住，另查暂停和权重更新。普通生成会进入[读锁保护的范围](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L938-L959)，权重更新有自己的[写入条件](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L2299-L2316)。确认实际运行模式后，再判断等待来自前端或[调度准入](/sglang/02-core-architecture/06-scheduler-deep-dive/)。
