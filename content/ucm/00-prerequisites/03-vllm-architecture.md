---
title: "从 vLLM 的一个调度步理解 UCM"
description: "沿一次外部命中区分查询、分配与可读时刻，再用 31、32、44 三个位置验证块表。"
weight: 3
---

vLLM V1 把请求切成若干调度步。scheduler 选择本步要处理的 token，KV cache manager 分配缓存块，worker 根据调度结果运行模型。在前缀缓存场景中，UCM 参与的时刻是“本地已命中多少、外部还命中多少、分配的目标块何时可读”。

{{< trace >}}
title: "本地查完之后，外部命中怎样进入一次调度"
actors: ["调度器", "设备块池", "UCM", "执行端"]
steps:
  - from: 0
    to: 1
    label: "查询本地"
    detail: "本例每块 128 个位置，输入开头有三个完整公共块，后面还有新问题。"
  - from: 1
    to: 0
    label: "本地覆盖 128"
    detail: "第一块仍在设备。外部只需补上后面的连续部分。"
  - from: 0
    to: 2
    label: "从位置 128 查询"
    detail: "前面的本地命中不再重复计算贡献。"
  - from: 2
    to: 0
    label: "可补 256"
    detail: "总覆盖 384 个位置。此刻设备还不能读取后两块。"
  - from: 0
    to: 1
    label: "分配两个目标块"
    detail: "引擎决定这次实际写到哪里。"
  - from: 0
    to: 3
    label: "下发块映射"
    detail: "加载元数据给出要读的块与本次的目标。"
  - from: 3
    to: 2
    label: "启动读取"
    detail: "执行端按元数据组织加载。"
  - from: 2
    to: 3
    label: "所需数据就绪"
    detail: "满足本层等待条件才消费，继续计算未覆盖的问题部分。"
{{< /trace >}}

假设每块装 128 个 token，请求开头有 384 个 token 与上次相同。其中第一块仍留在 HBM，第二、三块只在外部存储。调度器需要知道新增的是 **256** 个 token，再给外部数据分配目标块。末尾不同的问题仍需执行 prefill。这个例子的块长是为了便于计算，实际值由模型和引擎配置决定。

从支持 UCM 0.9.1 的 vLLM 0.30.0 代码，可以并排跟踪 [V1 scheduler](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py)、[KV cache manager](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/kv_cache_manager.py) 和 [UCM 回调](../04-vllm-integration/01-connector-interface.md)。

## 分清逻辑序号与物理块号

下图用块长 16 举例，同一请求的逻辑序列连续，设备块号可以分散。
{{< mechanism "ucm-physical-slot" >}}

块表只记录“逻辑块序号 → 物理块号”。位置和偏移都从零开始。用图中的块号验证一次跨页访问。

```python
block_table = [3, 7, 1]
block_size = 16
for position in [31, 32, 44]:
    logical, offset = divmod(position, block_size)
    physical = block_table[logical]
    print(position, physical, offset)
# 31 7 15
# 32 1 0
# 44 1 12
```

位置 44 虽然属于第三个逻辑块，却位于物理块 1 的第 13 格。这个例子缩小了块长以便看清地址。实际加载时，外部内容键负责找到数据，块表决定本轮写入的位置，二者的生命周期不同。
