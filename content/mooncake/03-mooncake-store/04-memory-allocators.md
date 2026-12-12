---
title: "内存分配器实现解析"
weight: 4
description: "用连续区间和 CacheLib 分配类的对照，解释总空闲、段对齐和最大可分配范围。"
---

假定要为一个副本申请 6 MiB，段内一共空闲 8 MiB，申请仍可能失败。分配器要找出符合大小、布局和对齐要求的实际区域。把“总量还剩多少”和“最大一段能给多少”分开，可以少查很多无关的网络配置。

## 看一段具体空间

下图只演示连续区间分配，假设每格 2 MiB。A、B、C、D 各占 4 MiB，释放 B 和 D 后，最大空洞仍是 4 MiB。

{{< stateboard >}}
title: "两个 4 MiB 空洞放不下连续 6 MiB"
rows: ["每格 2 MiB", "分配状态"]
steps:
  - title: "初始布局"
    detail: "八格共 16 MiB。字母相同表示同一次分配。"
    cells: [["0", "1", "2", "3", "4", "5", "6", "7"], ["A", "A", "B", "B", "C", "C", "D", "D"]]
    focus: [[1, 2], [1, 3], [1, 6], [1, 7]]
  - title: "释放 B 与 D"
    detail: "总空闲四格，任一连续区只有两格。6 MiB 需要连续三格。"
    cells: [["0", "1", "2", "3", "4", "5", "6", "7"], ["A", "A", "·", "·", "C", "C", "·", "·"]]
    focus: [[1, 2], [1, 3], [1, 6], [1, 7]]
  - title: "再释放 C"
    detail: "如果相邻空间可以合并，现在 2 至 7 能组成 12 MiB 的连续区域。"
    cells: [["0", "1", "2", "3", "4", "5", "6", "7"], ["A", "A", "·", "·", "·", "·", "·", "·"]]
    focus: [[1, 4], [1, 5]]
  - title: "新申请 E"
    detail: "本例让 E 使用格 2、3、4。图只说明能否放下，不规定真实分配器一定选这个地址。"
    cells: [["0", "1", "2", "3", "4", "5", "6", "7"], ["A", "A", "E", "E", "E", "·", "·", "·"]]
    focus: [[1, 2], [1, 3], [1, 4]]
{{< /stateboard >}}

## CacheLib 的分配单位

v0.3.14 的 [Slab 定义](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/include/cachelib_memory_allocator/Slab.h#L79-L88) 使用 `kNumSlabBits = 24`，所以每个 slab 是 `1 << 24` 字节，即 **16 MiB**。[段布局校验](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/allocator.cpp#L17-L23)检查基址、段大小与 slab 大小的关系。这个条件针对管理的内存区，不能由此推断每次对象申请都要占完整的 16 MiB。

| 结构 | 存什么 |
|---|---|
| SlabHeader | 池、分配类与分配单元大小，独立于数据区维护 |
| 一个已分配 slab | 在同一个池和分配类下，切成相同大小的单元 |
| 单元中的对象 | 实际有效长度可能小于分配单元，剩余部分不能直接给另一对象 |

例如假设某个分配类的单元为 1 MiB，一块 slab 可以按此尺寸划为 16 份。700 KiB 放进去后仍有 324 KiB 未使用。这和第一张图中夹在两次分配之间的空洞不同。详见[分配类约束](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/include/cachelib_memory_allocator/Slab.h#L35-L52)与[申请路径](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/allocator.cpp#L238-L268)。

## Offset 的句柄与回收

[`OffsetBufferAllocator::allocate`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/allocator.cpp#L408-L451) 取得底层分配句柄，再把它移入 `AllocatedBuffer`。释放时重置句柄并更新统计。诊断时将[最大空闲区域](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/allocator.cpp#L476-L491)和总空闲对照，还要核对可用段、配置和分配粒度。

选择分配器前先确认实际部署启用的类型。若在挂载阶段失败，检查基址与长度。挂载成功后才失败，要查所需的连续范围或可用分配类。若空间足够仍未找到合格位置，再查租户、放置策略和[段是否正在退出](/mooncake/03-mooncake-store/05-segment-replica/)。
