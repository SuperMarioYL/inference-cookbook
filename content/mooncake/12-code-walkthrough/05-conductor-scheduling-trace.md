---
title: "跟踪一次 Conductor 前缀查询"
weight: 5
description: "固定 32 个 token，按空索引、写入两块、移除一块三个时刻跟踪 Conductor 查询。"
---

从缓存事件出发更容易理解一次命中。某个引擎保存一组完整 KV 块，发布 `BlockStored`。Conductor 先要知道这是谁的事件。服务可以从配置静态注册，也可以通过 HTTP 或 RPC 动态注册。每个注册项带有发布端地址、实例、DP rank 和哈希规则。[源码设计](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/conductor-architecture-design.md)

1. `EventManager` 为已注册的发布方创建订阅连接。`ZMQClient` 读取消息序号和批次。
2. `KVEventHandler` 将事件转为该上下文中某个存储层的所有者记录。`PrefixCacheTable` 维护这些记录，引擎后来驱逐块时会更新这张表。
3. 路由器调用 `Query`。服务按注册的哈希规则计算传入前缀并查表，返回实例和层级命中结果。路由器结合实际负载进行决策。
4. 如果路由上的命中和最终实际加载不同，按事件序号、查询时刻与引擎内的驱逐记录对齐。查询与使用分属两个时刻。

接口示例从 [Python Conductor API](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/api-reference/python/conductor.md) 起步，事件格式见[发布方协议](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/publisher-design.md)。

## 用空索引建立对照

在带 `WITH_CONDUCTOR=ON` 的构建中启动 `mooncake_conductor`，确认默认 RPC 端口 13334 可访问。此时还没有注册发布者，可用下面的查询验证 RPC 本身。随后注册实际引擎、写入同一前缀并等事件到达，再查询同一批 token。[Python API](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/api-reference/python/conductor.md)

```python
from mooncake.conductor import ConductorClient, OK

with ConductorClient() as client:
    assert client.setup("127.0.0.1:13334") == OK
    result = client.query("my-model", block_size=16, token_ids=list(range(32)))
    assert result["ret"] == OK
    print(result["hits"])
```

## 把同一次查询重复三遍

保持示例中的 32 个输入 ID、块长 16，假设使用 vllm_v1 的完整块规则、只有一个发布者和一个 rank。以下是预期变化，实际输出取决于你接入的事件源。只调用 `register` 不会自动补出两块内容。

{{< trace >}}
title: "先有事件，再有查询命中"
actors: ["发布者", "Conductor", "路由器"]
steps:
  - from: 2
    to: 1
    label: "空索引查询"
    detail: "RPC 成功而 hits 为空，说明当前没有匹配的已登记实例。"
  - from: 0
    to: 1
    label: "登记发布端"
    detail: "配置相同模型、租户、块长和哈希规则。确认订阅已经建立。"
  - from: 0
    to: 1
    label: "存入 K1、K2"
    detail: "发布者保存两块并发出事件。等索引实际应用事件。"
  - from: 2
    to: 1
    label: "重复 32 个 ID"
    detail: "第二次查询，若只有这一条连续前缀，longest_matched 应为 32。"
  - from: 0
    to: 1
    label: "移除 K2"
    detail: "假设所有层都不再持有第二块，并且删除事件已经生效。"
  - from: 2
    to: 1
    label: "第三次查询"
    detail: "现在只剩 K1，预期最长覆盖为 16。"
{{< /trace >}}

检查 `hits` 中对应实例的 `longest_matched`，再看 `rank_matches` 所列的具体层级。若只删掉一份设备副本，主存或磁盘仍保留同一块，则总覆盖未必下降。这个对照假设最后一份 K2 已清掉。其他哈希策略可能处理末尾部分块或相邻 token 对，见[固定版查询契约](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/api-reference/python/conductor.md#query)。

若调用成功却一直返回空集合，在 [event_handler.cpp](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-conductor/src/kvevent/event_handler.cpp) 查事件接收和介质映射，再对照 [prefix_indexer.cpp](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-conductor/src/prefixindex/prefix_indexer.cpp) 的索引更新与命中查询。输入端与发布端要使用相同的模型名、块尺寸、租户和哈希约定。
