---
title: "Transfer Engine"
linkTitle: "Transfer Engine"
weight: 4
description: >
  高性能数据传输引擎与 RDMA 协议实现
---

先试[跨进程写入 13 字节](/mooncake/08-integration/03-python-api-overview/)，用地址与长度检查接口。再看[一个批次怎样拆成任务](/mooncake/04-transfer-engine/01-architecture-overview/)以及[谁判断传输已结束](/mooncake/04-transfer-engine/03-data-transfer-impl/)。真实 RDMA 环境还要核对[内存注册](/mooncake/04-transfer-engine/02-rdma-transport/)和[设备拓扑](/mooncake/04-transfer-engine/05-code-debug-traces/)。
