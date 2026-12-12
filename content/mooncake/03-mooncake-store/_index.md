---
title: "Mooncake Store"
linkTitle: "Mooncake Store"
weight: 3
description: >
  分布式 KVCache 存储引擎的核心实现原理
---

对象写不进去，先查[段与副本的空间](/mooncake/03-mooncake-store/01-storage-architecture/)和[分配器限制](/mooncake/03-mooncake-store/04-memory-allocators/)。写过却不可读时，沿[发布状态](/mooncake/03-mooncake-store/02-master-service/)检查，再看[持有者是否仍在线](/mooncake/03-mooncake-store/05-segment-replica/)。怀疑是驱逐时，用[分进程断点](/mooncake/03-mooncake-store/06-code-debug-traces/)对齐[租约与回收](/mooncake/03-mooncake-store/03-eviction-and-ha/)。
