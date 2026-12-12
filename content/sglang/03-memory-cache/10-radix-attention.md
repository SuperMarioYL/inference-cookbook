---
title: "RadixAttention 如何复用共同前缀"
weight: 2
description: "用同一棵树区分 token 共同前缀、设备可读槽、主机命中与实际新增输入。"
---

前缀树的每条边可以编码一段连续 token。查询从根开始，一旦下一个 token 不同，后续节点上的 KV 就不能当作该请求的连续前缀。以下用页粒度为 1 的普通全注意力缓存说明分叉。

{{< mechanism "sglang-radix" >}}

先把 A 的输入 `[11, 12, 13, 14]` 对应的 KV 保留在树上。再来 B `[11, 12, 21, 22]`，前两个 token 相同，因此 B 可以沿相同路径复用相应设备索引，后两个 token 需要执行。压缩边可以在分叉处分裂，产生共享前缀和两条独立后缀。若缓存页更大，命中还受页对齐约束。

## 最长共同前缀只是一个上限

先用 Python 计算两条输入从头开始相同的 token 数。

```python
a = [11, 12, 13, 14]
b = [11, 12, 21, 22]
common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
assert a[:common] == [11, 12]
assert b[common:] == [21, 22]
```

这个程序只比较输入 ID。假定相同命名空间，设备上仍留有对应内容，页长为 1 时两项都能复用。页长改为 4，这两个位置还凑不够一页，普通整页匹配不能直接复用半页。查看[匹配入口](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/radix_cache.py#L364-L389)还会发现 `extra_key`，不同适配器或缓存隔离条件也可能把两条路径分开。

## 从边上的 ID 到物理槽

| 树上片段 | 在哪条路径 | 示例设备槽 |
|---|---|---|
| 11、12 | A 和 B 共享 | 8、9 |
| 13、14 | A 的分支 | 20、21 |
| 21、22 | B 的分支 | 30、31 |

两份请求的逻辑位置 0、1 都指向同一组设备槽。正在使用的节点需要保护，解除引用后才能按驱逐规则考虑回收。[内存池篇](/sglang/03-memory-cache/11-memory-pool/)展示这三个片段怎样写入两行映射。

## 接入 HiCache 后改变了什么

设备为 L1，主机为 L2，外部存储可以作为 L3。相同的 [11,12] 在不同层有副本，对 B 的意义不同。以下三种情形各自从独立初态开始。

{{< stateboard >}}
title: "查到两个位置和能直接读取是两件事"
rows: ["观察量", "设备已有", "仅主机有", "仍在预取"]
steps:
  - title: "查到位置"
    detail: "表格只跟踪共享的两个位置。设备已有时不需额外搬回。"
    cells: [["设备可读", "后续动作"], ["2", "直接用"], ["0", "搬回"], ["0", "等预取"]]
    focus: [[1, 0], [2, 1], [3, 1]]
  - title: "重新核对就绪"
    detail: "假设第二种情形成功搬回两项，第三种情形还没有完成。要按本轮实际可用长度确认。"
    cells: [["设备可读", "后续动作"], ["2", "算后缀"], ["2", "算后缀"], ["0", "仍在等"]]
    focus: [[2, 0], [2, 1], [3, 1]]
{{< /stateboard >}}

[MatchResult](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/base_prefix_cache.py#L269-L313)中的 `device_prefix_len` 说明设备已匹配的长度。`host_hit_length` 描述主机命中的部分。结合 `last_device_node`、`best_match_node` 和后续调度结果再判断实际使用量。不能把不同阶段记录的命中长度直接相加。进入[调度准入](/sglang/02-core-architecture/06-scheduler-deep-dive/)时，还可能因为预取未完成而暂缓。

一棵树回答当前 worker 缓存了哪些前缀。服务有多个 worker 时，请求发给谁也会影响命中。[Dynamo 的两名 worker 示例](/dynamo/04-kv-cache-system/03-kv-aware-router/) 讲的是路由层的这个选择。

[匹配参数与结果](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/base_prefix_cache.py) · [树匹配与节点保护](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/radix_cache.py) · [HiCache 设计](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/hicache_design.mdx)
