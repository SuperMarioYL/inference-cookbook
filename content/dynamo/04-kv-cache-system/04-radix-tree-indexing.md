---
title: "路由索引怎样表达共享前缀"
weight: 4
description: "用 ABC 与 AX 的共同前缀解释节点成员、压缩边内失配和 worker 退出。"
---

P1 报告自己缓存了 A、B、C，P2 缓存了 A、X。新请求要 A、B、D。A 的成员集合有两名 worker，遇到 B 时只剩 P1，遇到 D 时没有匹配。返回给路由器的重叠长度分别为两块和一块。

## Trie 与压缩前缀树

普通前缀树（Trie）可以每个节点表示一个块键，节点同时记录持有这个前缀的实例。若 B 和 C 之间没有其他分支，压缩树可以将这段连续路径放在同一条边上，减少单独的节点。查找仍需逐块比较标签。即使没有完全通过这条边，也能认出匹配了 B。

{{< mechanism "dynamo-prefix-members" >}}

图中将成员和压缩路径画在一起，解释的是连续匹配的语义。具体索引可以采用不同的存储与分片方式，见 [1.6.2 的索引实现](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/kv-router/src/indexer/README.md)。

## 对包含分叉的请求进行查找

| 输入 | P1 持有 ABC | P2 持有 AX | 停止原因 |
|---|---:|---:|---|
| ABD | 2 | 1 | 分别在第三和第二个块失败 |
| AXC | 1 | 2 | P1 虽然有 C，但在 X 处已经分叉 |
| X | 0 | 0 | X 并非登记在根下的起始块 |

若 P1 退出并完成索引清理，P2 的 A 仍要保留。下一次查 ABD，P2 仍能匹配一个块。若退出事件还在路上，索引视图可能与实际不符。此时应区分[查询时刻与执行时刻](/dynamo/04-kv-cache-system/06-kv-event-system/)，并检查当前使用的[路由集成路径](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/kv_router/indexer/mod.rs)。
