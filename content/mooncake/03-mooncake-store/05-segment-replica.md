---
title: "Segment 与 Replica 管理"
weight: 5
description: "以 S0 和 S1 两份副本为例，区分平滑退出、停止分配、句柄失效与提交卸载。"
---

同一对象 K 在两个段 S0、S1 各有一份可读内存副本。S0 准备离场时，要分开回答两个问题。新写入还会不会落到 S0？已经指向 S0 的副本描述还能否使用？在 Mooncake v0.3.14 中，这两件事可以在不同时间发生。

## 从一个对象定位到段

| 记录 | 谁需要 | 作用 |
|---|---|---|
| 客户端 ID 和段 ID | Master | 识别由哪个持有者贡献内存，失联时找出相关段 |
| 段址、长度与传输端点 | 分配器与传输层 | 决定可分配区域及访问路径 |
| 对象 key 与副本描述 | 读客户端 | 按租户查到有效副本，再依据介质和描述取回字节 |

读取[段挂载入口](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/segment.cpp#L167-L218)时，先看校验和分配器注册是否成功。若使用 CacheLib，还应按[实际 slab 大小](/mooncake/03-mooncake-store/04-memory-allocators/)确认对齐。挂载了一个空段，并不表示已有任何对象发布。

## 从停止新分配到旧句柄失效

{{< stateboard >}}
title: "S0 离场期间如何读 K"
rows: ["阶段", "新分配到 S0", "K 在 S0", "K 在 S1"]
steps:
  - title: "正常服务"
    detail: "S0、S1 均有 K。这里假设 S0 的容量与策略允许新分配。"
    cells: [["正常"], ["允许"], ["有效"], ["有效"]]
    focus: [[1, 0], [2, 0], [3, 0]]
  - title: "开始平滑退出"
    detail: "平滑准备阶段从候选分配器中移除 S0。已有对象位置还要分别核对。"
    cells: [["停止接单"], ["禁止"], ["待核验"], ["有效"]]
    focus: [[1, 0], [2, 0]]
  - title: "使注册失效"
    detail: "当进入使注册失效的卸载阶段，不能再依赖 S0 旧句柄读取数据。"
    cells: [["正在卸载"], ["禁止"], ["失效"], ["有效"]]
    focus: [[2, 0]]
  - title: "完成移除"
    detail: "示例中 S1 仍有有效副本，下一次查询可以只返回 S1。"
    cells: [["已移除"], ["禁止"], ["无"], ["有效"]]
    focus: [[3, 0]]
{{< /stateboard >}}

[`PrepareGracefulUnmountSegment`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/segment.cpp#L479-L520) 移除后续分配机会。对照普通的 [`PrepareUnmountSegment`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/segment.cpp#L436-L477)，后者还使注册失效并进入 `UNMOUNTING`。图中为了比较，分别展开停止分配和失效两个阶段。直接卸载不必先经历完整平滑等待。

[`CommitUnmountSegment`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/segment.cpp#L560-L605) 继续清理持有者与段的索引。读者应按新的查询结果选副本，不保留过期指针。若 S0 原来是唯一位置，即使 Master 仍能访问，也不能据此断定有可用字节。

## 不同介质的描述能否互换

内存副本可带缓冲地址、长度和传输端点。节点本地磁盘副本需要通过持有者准备读取，分布式文件系统还可能需要文件和偏移信息。不能把所有描述都按内存指针解读。详见[元数据与副本类型](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/store/metadata-management.md)及[持有者失联处理](/mooncake/03-mooncake-store/03-eviction-and-ha/)。
