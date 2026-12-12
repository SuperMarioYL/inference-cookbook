---
title: "KV Cache 管理与路由"
linkTitle: "KV Cache 管理与路由"
weight: 4
description: "Dynamo 的 KV Cache 管理系统，包括智能路由、RadixTree 索引和多层存储能力"
---

[前缀索引](/dynamo/04-kv-cache-system/04-radix-tree-indexing/)给出可能可复用的长度，[路由器](/dynamo/04-kv-cache-system/03-kv-aware-router/)还会考虑负载。要判断一块 KV 真的能不能用，再查[块管理器中的引用与副本](/dynamo/04-kv-cache-system/05-kv-cache-manager/)。
