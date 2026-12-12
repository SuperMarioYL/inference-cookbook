---
title: "TENT 传输运行时"
linkTitle: "TENT 传输运行时"
weight: 5
description: >
  下一代拓扑感知传输引擎 - Transfer Engine NEXT
---

TENT 先根据内存类型和可达性[确定可用后端](/mooncake/05-tent/03-transport-backends/)。选中 RDMA 后，还可以按[链路状态分配切片](/mooncake/05-tent/01-design-overview/)。若需要主机中转，再查[谁持有暂存缓冲](/mooncake/05-tent/02-runtime-internals/)。
