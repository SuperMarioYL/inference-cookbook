---
title: "存储层"
description: "用主机上两块数据的真实读回理解 Store 查询、任务完成、管线选择和跨实例可见性。"
linkTitle: "存储层"
weight: 20
sidebar:
  order: 20
---

从[两个 4 KiB 主机缓冲的写入与读回](./03-posix-backend.md)开始。能查到块后，接着要问它是否已经搬到了目标地址。用 [Store 接口](./01-storage-abstraction.md) 区分查询、提交和完成。

选择后端时，先查[配置名对应的工厂](./02-factory-pattern.md)，再看[同一次加载怎样经过主机与文件](./05-pipeline-composition.md)。另一个实例读不到时，先验证[共享范围](./06-distributed-backends.md)，再[按阶段排查](./07-storage-debug.md)。
