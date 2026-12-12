---
title: "服务发现怎样维护实例集合"
weight: 6
description: "从实际 file 模式回显切入，比较快照与租约事件如何更新客户端的候选集合。"
---

worker 启动后注册可服务的端点，client 查询并跟踪这个端点的成员集合。一个端点下可以有多个实例。发现负责让候选实例可见，具体某次请求选中谁还要经过路由。

单机快速开始用文件后端，可在同一主机演示注册、查找和退出。裸机常用 etcd，其租约与 keep-alive 用于清理消失的实例。在 Operator 部署中，Kubernetes 后端使用 DynamoWorkerMetadata 和 EndpointSlice。进入集群后应查看实际发现后端，etcd 专有的键和租约检查仅适用于选择了 etcd 的环境。

若两个实例都已启动但 frontend 看不到模型，顺序检查 worker 是否完成初始化、是否注册正确 namespace/endpoint、frontend 是否读取同一个发现后端。实例被发现后仍可能因执行或网络问题不能处理请求。

## 对照一次 file 模式的真实调用

在同一容器内先启动 [echo 服务与客户端](/dynamo/06-python-sdk/03-service-decorators/)，保持 `DYN_DISCOVERY_BACKEND=file`。客户端可依次观察 `endpoint.client()` 返回、`wait_for_instances()` 完成、`await client.generate(...)` 返回流、异步迭代取得第一项。如果只把客户端的组件名换成另一个未注册的名字，等待实例会停在第二步。如果能发现实例但处理函数抛出错误，就已越过第二步，应检查请求平面与 handler。

同一实验迁到两台主机时，要先确认二者是否能观察同一成员集合，并能访问服务实际公布的地址。本机文件发现避免了 etcd 依赖，但本地目录、容器网络与远端可达性是不同约束。

## 从一次快照接上变更

用 etcd 的修订号解释为什么初始列表和订阅不能脱开。下面 r、r+1、r+2 只用于这组顺序例子，假设中间没有其他写入。实际要从快照对应的修订边界继续观察，不能假定每次成员变化的编号都恰好加一。

{{< stateboard >}}
title: "客户端怎样把 P1 换成 P2"
rows: ["最新记录", "后端成员", "客户端成员"]
steps:
  - title: "初次读取"
    detail: "客户端取得修订 r 的快照，知道 P1 在线。"
    cells: [["r"], ["P1"], ["P1"]]
    focus: [[0, 0], [2, 0]]
  - title: "P2 刚注册"
    detail: "服务端清单已有 P2，前端还没有处理该事件。"
    cells: [["r+1"], ["P1、P2"], ["P1"]]
    focus: [[1, 0]]
  - title: "应用新增"
    detail: "假如首次快照和后续观察之间有缺口，P2 就可能被遗漏。"
    cells: [["r+1"], ["P1、P2"], ["P1、P2"]]
    focus: [[2, 0]]
  - title: "P1 的记录删除"
    detail: "客户端收到下一条删除通知，今后只能选中 P2。"
    cells: [["r+2"], ["P2"], ["P2"]]
    focus: [[1, 0], [2, 0]]
{{< /stateboard >}}

## 在 etcd 模式下追踪租约

正常退出与进程失联的记录清理时机不同，详见[最后续租、删除与客户端更新](/dynamo/05-distributed-communication/03-etcd-integration/)。切换到 file 或 Kubernetes 时，仍然要查初始清单和后续更新，但不能直接套用上面 etcd 的修订号与租约。

[部署与发现模式](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md) · [发现接口](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/discovery/mod.rs) · [本地文件发现](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/cli/getting-started/quickstart.mdx)
