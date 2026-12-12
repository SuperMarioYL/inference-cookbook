---
title: "P2P Store 如何分发一份模型检查点"
weight: 1
description: "用两个缓冲区的检查点说明 P2P Store 的注册、分片、接收布局校验与撤销。"
---

训练进程已经有模型权重和优化器状态两段内存，要把它们作为同一个检查点交给另一台机器。Mooncake P2P Store 的 Go 接口把这个对象叫作 payload。发布者把名字和各段位置登记到目录，接收者查询目录，再从可用来源拉取分片。已完成的副本也可以成为下一次拉取的来源。

这里使用 v0.3.14 的 [Go P2P Store](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-p2p-store/src/p2pstore/core.go)。如果你想在 Python 中按对象 key 存取推理缓存，可直接读 [Mooncake Store 教程](/mooncake/00-beginner-guide/03-quick-start-tutorial/)。

## 注册两段内存，为什么不能只记总长度

设对象名为 `model-epoch-100`，模型占 96 MiB，优化器占 32 MiB，分片上限 64 MiB。每段从自己的起点开始分片。虽然总长是 128 MiB，实际产生三片。

| 分片 | 所属段 | 段内偏移 | 长度 |
|---|---|---:|---:|
| 0 | 模型 | 0 | 64 MiB |
| 1 | 模型 | 64 MiB | 32 MiB |
| 2 | 优化器 | 0 | 32 MiB |

{{< stateboard >}}
title: "总字节相同，分段不同"
rows: ["分片", "源段", "目的段", "结果"]
steps:
  - title: "先看登记布局"
    detail: "第一段末尾有一个 32 MiB 的短片，第二段从自己的偏移 0 开始。"
    cells: [["0", "1", "2"], ["模型", "模型", "优化器"], ["·", "·", "·"], ["64 MiB", "32 MiB", "32 MiB"]]
    focus: [[0, 1], [0, 2]]
  - title: "只报一个 128 MiB 区间"
    detail: "接收方只传一个长度，和登记时的两段不符。布局校验在开始读取前就会拒绝。"
    cells: [["0", "1", "2"], ["模型", "模型", "优化器"], ["单段", "单段", "·"], ["拒绝", "·", "·"]]
    focus: [[2, 0], [2, 1], [3, 0]]
  - title: "按原顺序提供两段"
    detail: "接收方传入两个本地地址和长度 96、32 MiB。分片能够按原顺序写入，实际传输还要单独检查结果。"
    cells: [["0", "1", "2"], ["模型", "模型", "优化器"], ["模型", "模型", "优化器"], ["对应", "对应", "对应"]]
    focus: [[2, 0], [2, 1], [2, 2]]
{{< /stateboard >}}

[`validateReplicaLayout`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-p2p-store/src/p2pstore/core.go#L381-L402) 比较长度列表的项数、每一项的长度以及由此推导的分片数。接收者可以使用与发布者不同的地址，但不能把 `SizeList` 换成只含 `TotalSize` 的列表。即使底层只分配了一片连续空间，也要按正确边界传入两个地址及两段长度。

## 两个进程各做什么

下图约定只有一个接收者。最后的确认由应用协调，`Register` 返回本身并不表示其他机器已经拉完。

{{< trace >}}
title: "何时能撤销发布"
actors: ["训练端", "目录", "推理端", "传输引擎"]
steps:
  - from: 0
    to: 1
    label: "登记两段"
    detail: "训练端保持两段内存不变，登记名字、布局与分片位置。"
  - from: 2
    to: 1
    label: "按名称查找"
    detail: "List 使用前缀过滤，调用方还需核对完整名称。"
  - from: 1
    to: 2
    label: "返回 SizeList"
    detail: "接收端核对段数与容量，准备独立的本地缓冲。"
  - from: 2
    to: 3
    label: "提交拉取"
    detail: "GetReplica 根据目录记录找到每个分片的可用来源。"
  - from: 3
    to: 2
    label: "完成三片"
    detail: "接收端还要完成版本复核和副本登记，才能把 GetReplica 视为成功。"
  - from: 2
    to: 0
    label: "应用确认"
    detail: "推理端核对内容后通知训练端。多读者时还要等其余依赖原来源的读取结束。"
  - from: 0
    to: 1
    label: "撤销原来源"
    detail: "本例确认不再有读取依赖原来源后，由发布者执行 Unregister。"
{{< /trace >}}

## 读 Go 接口的最小片段

以下是两个不同进程中的调用片段，省略设备内存分配、应用层确认通道和进程入口。假设两端已有独立的 `*p2pstore.P2PStore`，共用同一元数据服务。`ctx` 是有效的 Go 上下文。地址均由各自进程持有的稳定缓冲提供，不能在访问仍在进行时移动或释放。

发布端参数的顺序决定后面的分片布局。示例使用支持相应设备内存的传输环境，分片上限只是本文的选择。

```go
const name = "model-epoch-100"
addresses := []uintptr{modelAddr, optimizerAddr}
sizes := []uint64{96 << 20, 32 << 20}
if err := store.Register(ctx, name, addresses, sizes, 64<<20, "cuda:0", false); err != nil {
    return err
}
```

接收端提前准备了 96 MiB 和 32 MiB 的缓冲。对实际应用，先核对名称和版本，再根据实际布局分配。下面把不符合当前检查点格式的对象直接报错。

```go
const name = "model-epoch-100"
objects, err := store.List(ctx, name)
if err != nil {
    return err
}
var sizes []uint64
for _, obj := range objects {
    if obj.Name == name {
        sizes = obj.SizeList
        break
    }
}
if len(sizes) != 2 || sizes[0] != 96<<20 || sizes[1] != 32<<20 {
    return fmt.Errorf("checkpoint %s missing or layout changed", name)
}
dst := []uintptr{localModelAddr, localOptimizerAddr}
if err := store.GetReplica(ctx, name, dst, sizes); err != nil {
    return err
}
```

接收者核验实际内容后再发出完成确认。读取失败时，将失败传给协调者，禁止把半份检查点当成可用模型。原发布者停止提供数据时调用 `Unregister(ctx, name)`，接收者停止提供副本时使用 `DeleteReplica(ctx, name)`。两端都应检查操作结果，在确认不再有相关访问后再回收内存。

从 [构造函数](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-p2p-store/src/p2pstore/core.go#L73-L107) 可以看到，目录客户端与实际传输引擎有不同职责。下一篇沿[并发发布、分片拉取与版本复核](/mooncake/06-p2p-store/02-implementation-analysis/)读一次来源发生变化的场景。
