---
title: "PagedAttention 分页注意力"
weight: 1
description: "用同一张块表追踪位置 15、16、35 和 48，区分物理槽、可复用前缀与空闲块。"
---

请求 A 的第 16 个和第 17 个 token 在逻辑上相邻，但 KV 可以分别写进物理槽 95 和 32。PagedAttention 允许注意力按块表找到属于同一条序列的历史，不要求它在显存里连成一段。

## 为什么总空间够仍然放不下

假设有一段 8 GiB 的空间，A、B、C 各预留连续 2 GiB。B 结束后，最大单段仍只有 2 GiB。下图把每 GiB 画成一格，为说明分配方式临时采用 1 GiB 这个教学粒度。

{{< stateboard >}}
title: "一个 3 GiB 申请碰到两个空洞"
rows: ["地址起点", "占用"]
steps:
  - title: "三个请求已分配"
    detail: "每格 1 GiB，末尾还有连续 2 GiB。"
    cells: [["0", "1", "2", "3", "4", "5", "6", "7"], ["A", "A", "B", "B", "C", "C", "·", "·"]]
    focus: [[1, 2], [1, 3]]
  - title: "释放 B"
    detail: "总空闲 4 GiB，但已有的 C 把两段空闲隔开。要求连续 3 GiB 的 D 进不来。"
    cells: [["0", "1", "2", "3", "4", "5", "6", "7"], ["A", "A", "·", "·", "C", "C", "·", "·"]]
    focus: [[1, 2], [1, 3], [1, 6], [1, 7]]
  - title: "允许按格取用"
    detail: "D 的三格可以依次映射到 2、3、6，还剩一格。"
    cells: [["0", "1", "2", "3", "4", "5", "6", "7"], ["A", "A", "D", "D", "C", "C", "D", "·"]]
    focus: [[1, 2], [1, 3], [1, 6]]
{{< /stateboard >}}

这种分散的空闲叫外部碎片。另一种浪费发生在已经分配的块里，例如尾块还没写满。下面换回实际按 token 计数的例子。

## 一张表怎样同时支持写和读

统一从 0 编号。每块 16 个槽，A 依次取得物理块 P5、P2、P8、P12。块表的下标是逻辑块号，表内的值是物理块号。位置除以块长的商用于查表，余数是块内偏移，查表后偏移不变。

{{< mechanism "vllm-slot-address" >}}

```python
def slot(position, block_ids, block_size=16):
    logical, offset = divmod(position, block_size)
    return block_ids[logical] * block_size + offset

blocks = [5, 2, 8, 12]
assert [slot(p, blocks) for p in (15, 16, 32, 35, 48)] == [95, 32, 128, 131, 192]
```

如果本轮写位置 35，准备输入的一侧可预先算好写入索引 `slot_mapping`。读历史时，注意力后端还需要块表和有效长度。取到 P8 不代表它的 16 格都已经有效。

{{< trace >}}
title: "越过第 16 个位置时分配新块"
actors: ["调度器", "缓存管理", "执行侧", "KV 池"]
steps:
  - from: 0
    to: 1
    label: "还需一格"
    detail: "A 的前 16 格已经写在 P5。当前还没有第二块。"
  - from: 1
    to: 0
    label: "追加 P2"
    detail: "本次分配成功，A 的表从 [5] 变成 [5,2]。"
  - from: 0
    to: 2
    label: "提交位置 16"
    detail: "调度输出携带块更新，执行侧把位置 16 换算为物理槽 32。"
  - from: 2
    to: 3
    label: "写槽 32"
    detail: "第 17 个输入的键值在 P2 的首格，旧的 16 格继续留在 P5。"
  - from: 3
    to: 2
    label: "按表读取"
    detail: "查询读取 P5 的 16 格与 P2 的第 1 格。计算分数需要键，按权重汇总需要值。"
{{< /trace >}}

[执行侧算槽的入口](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/block_table.py#L153-L181)有不同映射模式。这里采用普通整块、单设备的 KV 槽映射。物理槽 131 是一个位置的编号，并非显存字节地址。

## 块里的数据怎样组织

在单层中，需要考虑块、块内位置、KV 头、每头分量和 K/V 两类数据。跨层估算容量时再汇总对应的各层。具体的轴排列与步长由后端决定。以 [FlashAttention 前向接口](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/attention/backends/flash_attn.py#L1194-L1205)为例，查询按查询头组织，键和值按 KV 头组织。查看设备中的实际布局时还要核对所选后端的缓存张量和步长。可从 [0.33.0 后端选择](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/attention/selector.py)和[缓存规格](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/kv_cache_interface.py#L557-L608)进入。

若一个位置跨层占 512 KiB，16 个位置就是 8 MiB。35 个位置的有效载荷为 17.5 MiB，三个已分配块为 24 MiB，差值 6.5 MiB。

{{< stateboard >}}
title: 同一个请求的尾块能空多少
rows: ["物理块", "已用槽位", "空余槽位"]
steps:
  - title: "序列长 35"
    detail: "三个已分配块共 48 个槽，尾块只用 3 个，空余 13 个，占已分配空间约 27.1%。"
    cells: [["P5", "P2", "P8", "·"], ["16", "16", "3", "·"], ["0", "0", "13", "·"]]
    focus: [[0, 2], [1, 2]]
  - title: "增长到 48"
    detail: "第 3 个块填满，48 个槽全部使用。"
    cells: [["P5", "P2", "P8", "·"], ["16", "16", "16", "·"], ["0", "0", "0", "·"]]
    focus: [[1, 2]]
  - title: "再增加 1 个位置"
    detail: "引擎为位置 48 另取一块。49 个位置放进 64 个槽，尾块余 15 个，占约 23.4%。"
    cells: [["P5", "P2", "P8", "P12"], ["16", "16", "16", "1"], ["0", "0", "0", "15"]]
    focus: [[0, 3], [1, 3]]
{{< /stateboard >}}

最后一帧的位置 48 是第 49 个输入，写到 P12 的第一格。一个没有预留额外槽、只对尾部取整且没有共享的请求，尾部至多空 15 格。

## 多条请求能否共享同一块

B 在 A 写完前 32 个位置后到来。如果同一缓存上下文中两个整块都命中，B 可以得到 [5,2,9]，A 仍持有 [5,2,8]。后缀分别写入 P9 和 P8。共享的整块没有被改写，分配新后缀也无需复制前两块。

| P5 所处时刻 | 活动引用 | 在空闲队列中 | 旧键仍能查到 P5 |
|---|---:|---|---|
| A、B 同用 | 2 | 否 | 是 |
| 仅 B 使用 | 1 | 否 | 是 |
| 两者都结束，保留前缀 | 0 | 是 | 是 |
| 被重新分配给其他内容 | 1 | 否 | 否 |

[块池的归还逻辑](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py#L825-L847)允许仍有缓存键的零引用块回到空闲队列。下次能否命中取决于查找和覆盖的先后。[管理器](/vllm/03-core-modules/02-kv-cache-manager/)解释可命中多少，[块池](/vllm/03-core-modules/03-block-pool/)解释命中后如何保护这些位置。

当 KV 空间限制了并发，分页节省的槽位可以让更多请求进入执行批。比较部署时，固定模型、显存预算、输入和输出长度，分别记录能同时接纳的请求数与每秒输出 token。论文中的性能数字对应当时的模型、请求分布与对照实现。[PagedAttention 原论文](https://arxiv.org/abs/2309.06180)
