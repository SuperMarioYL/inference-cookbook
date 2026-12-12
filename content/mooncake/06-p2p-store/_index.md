---
title: "P2P Store"
linkTitle: "P2P Store"
weight: 6
description: >
  点对点对象存储与 Checkpoint 支持
---

| 要分发的内容 | 调用方式 | 入口 |
|---|---|---|
| 模型检查点的多段已注册内存 | Go P2P Store，按名字查布局和来源 | [发布与拉取](/mooncake/06-p2p-store/01-overview-and-api/) |
| 可按 key 查找的缓存对象 | Mooncake Store，经 Master 查副本 | [单机读写](/mooncake/00-beginner-guide/03-quick-start-tutorial/) |

前一种路径读到一半时来源可能变化。可沿[分片、版本与重试](/mooncake/06-p2p-store/02-implementation-analysis/)查看接收者怎样决定是否保留结果。
