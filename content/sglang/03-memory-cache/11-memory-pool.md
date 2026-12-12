---
title: "内存池管理"
weight: 3
description: "把两个请求的前缀索引填进请求行，再跟踪一行归还、树节点解锁和物理空间回收。"
---

给请求 B 分配了一行，就等于给它分配好了所有 KV 吗？先把两种空间分清。请求行是一张索引表中的一行，记录每个逻辑位置指向哪里。模型每层的 K、V 才是真正要读写的数据。

## 从四个输入位置追到四个物理槽

沿用[前缀树](/sglang/03-memory-cache/10-radix-attention/)的输入。A 已处理 [11,12,13,14]，映射到 [8,9,20,21]。B 带来 [11,12,21,22]。设页长为 1，使用同一缓存命名空间，A 的前两个位置仍可读。下图中的槽号是教学分配结果，不能从 token ID 推算出来。

{{< stateboard >}}
title: "请求行怎样连到分散的 KV 槽"
rows: ["逻辑位置", "A 的槽", "B 的槽", "B 的输入"]
steps:
  - title: "查到两个位置"
    detail: "按前缀匹配从 A 复用槽 8、9。后两项的内容没有命中。"
    cells: [["0", "1", "2", "3"], ["8", "9", "20", "21"], ["8", "9", "·", "·"], ["11", "12", "21", "22"]]
    focus: [[2, 0], [2, 1]]
  - title: "分配新槽"
    detail: "假设给 B 的后缀分配了槽 30、31。B 的逻辑位置 2 中的 token ID 是 21，存储位置却是 30。"
    cells: [["0", "1", "2", "3"], ["8", "9", "20", "21"], ["8", "9", "30", "31"], ["11", "12", "21", "22"]]
    focus: [[2, 2], [2, 3], [3, 2]]
  - title: "归还 B 的请求行"
    detail: "B 结束后它的请求行可以复用。A 仍能访问 8、9。后缀的存储是否可回收还要查看缓存树。"
    cells: [["0", "1", "2", "3"], ["8", "9", "20", "21"], ["·", "·", "·", "·"], ["·", "·", "·", "·"]]
    focus: [[1, 0], [1, 1]]
{{< /stateboard >}}

假设 A 借到请求行 3，B 借到行 7。模型某层要读 B 的逻辑位置 2，先由 `req_to_token[7, 2]` 得到物理槽 30，再到这一层的 K、V 缓冲访问相应内容。下一层仍有自己的数据，不能把槽号当成指向某层的字节地址。

```python
# 只模拟索引关系，不分配设备显存。
rows = {3: [8, 9, 20, 21]}
shared = rows[3][:2]
rows[7] = shared + [30, 31]
assert rows[7][2] == 30
tree_slots = set(rows[3]) | set(rows[7])  # 假设两段均被保留
rows.pop(7)
assert rows[3][:2] == [8, 9]
assert {30, 31} <= tree_slots
```

## 读 0.5.23 的三个接口

1. [RadixCache.match_prefix](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/radix_cache.py#L364-L389)接收 MatchPrefixParams，返回 [MatchResult](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/base_prefix_cache.py#L269-L313)。按名称读取 `device_prefix_len` 和 `last_device_node`。前者是命中长度，后者定位节点。主机命中另看 `host_hit_length`。结果不只包含两个字段。
2. [ReqToTokenPool.alloc](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/memory_pool.py#L399-L435)接收请求列表，已有 KV 的分块请求可能沿用原行。新行不足时返回 None。行 0 给图重放的补齐输入使用，正常空闲行从 1 开始。看表时记下 `req.kv.req_pool_idx`。
3. [请求行的 free](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/memory_pool.py#L462-L465)接收请求对象，归还行并清除其行号。真正的设备缓存可沿 [MHATokenToKVPool](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/memory_pool.py#L2184)查看，分配和回收槽位还受缓存引用约束。

## 当每页容纳四个位置

前面的教学槽按一个位置分配。改用每页四个位置，设一个序列有八个位置，逻辑页依次映射到物理页 5 和 2。按从零编号的页内布局，逻辑位置 3 在 5×4＋3＝23，位置 4 在 2×4＋0＝8。相邻逻辑位置可以跨到更小的物理编号。

此时两请求只共享开头两个 token，不能沿用原先按一项为页计算的整页命中量。要先按页对齐，再核对设备上实际匹配的长度。

## 归还、解锁和驱逐

[树的插入逻辑](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/radix_cache.py#L450-L489)从请求行取按页对齐的索引写入缓存。请求不再使用某段时，可以解除相应节点的保护。若内容留在树里，不能再把它指向的槽当成无主空间归还第二次。

只有实际走到[驱逐路径](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/radix_cache.py#L552-L580)才会把选中的叶子对应的存储交还分配器。验证时分别记录可用请求行、可驱逐 token 和空闲物理槽，三者可以在三个不同时间变化。[下一篇](/sglang/03-memory-cache/12-eviction-policy/)跟踪哪一个叶子会先被选中。
