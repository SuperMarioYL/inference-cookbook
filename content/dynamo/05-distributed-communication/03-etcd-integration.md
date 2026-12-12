---
title: "etcd 模式下的注册与失效"
weight: 3
description: "从最后一次续租追到前端移除实例，比较主动撤销和失联过期的区别。"
---

选用 etcd 作为发现后端时，Dynamo 用它维护成员记录。worker 注册端点、续租，client 观察记录变化。worker 正常关闭会清理注册。突然退出时，租约失效需要时间，因此客户端短时间还可能见到失联实例。

裸机环境应先核对 `ETCD_ENDPOINTS` 和命名空间，再看 worker 是否持续可续租、客户端是否看得到成员更新。在 Kubernetes Operator 或显式 file 发现环境，成员记录由对应后端维护，诊断应转到 Kubernetes 对象或共享发现目录。发现记录保存元信息，请求内容和模型 KV 张量沿各自路径传输。

## 租约如何从创建走向失效

假设 P1 将注册键绑定到一份 10 秒租约，P2 仍在线。下图比较正常关闭时撤销和突然失联后到期两种情况，时间只用于解释，非默认配置。

{{< stateboard >}}
title: "同一份注册记录的两种退出方式"
rows: ["时刻", "主动撤销", "突然失联", "观察者"]
steps:
  - title: "0 秒"
    detail: "最近一次续租成功，两种情况下 P1 都在名单内。"
    cells: [["0 秒"], ["有效"], ["有效"], ["可见 P1"]]
    focus: [[1, 0], [2, 0]]
  - title: "3 秒"
    detail: "假设正常退出时撤销成功。突然退出的一侧没有主动清理，仍在租约保护窗口。"
    cells: [["3 秒"], ["键已删"], ["仍有效"], ["等更新"]]
    focus: [[1, 0], [2, 0]]
  - title: "10 秒"
    detail: "假设服务端此时确认失联路径的租约到期，删除对应键。"
    cells: [["10 秒"], ["键已删"], ["到期删除"], ["等失联通知"]]
    focus: [[2, 0]]
  - title: "11 秒"
    detail: "观察者已经应用删除事件，本例只剩 P2。"
    cells: [["11 秒"], ["已移出"], ["已移出"], ["只见 P2"]]
    focus: [[3, 0]]
{{< /stateboard >}}

## 把四个时间点分开记录

对齐最后一次续租、worker 停止、发现端删除记录、前端应用变更四个时间点。若一条 RPC 先失败而对应键还在，可以沿[服务发现与快照](/dynamo/02-runtime-layer/06-service-discovery/)检查前端读到的版本。一个已经离线的进程不需要再收到本地取消信号，服务端也能按到期规则清理记录。

[发现模式](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md) · [etcd 客户端](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/transports/etcd.rs) · [发现契约](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/discovery/mod.rs)
