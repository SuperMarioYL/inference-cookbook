---
title: "Runtime 双层设计"
weight: 3
description: "以 echo 的启动和关闭区分 Runtime 与 DistributedRuntime、主执行器与后台执行器。"
---

运行 [echo 服务与客户端](/dynamo/06-python-sdk/03-service-decorators/)时，两个进程都需要自己的执行器，也都要找到同名端点。Dynamo 1.6.2 用本地 `Runtime` 管理执行句柄和关闭信号，`DistributedRuntime` 再结合发现和通信配置，让独立进程能互相调用。

## Runtime 在哪一层

```mermaid
flowchart TB
    A["echo 进程"] --> B["DistributedRuntime"]
    B --> C["本地 Runtime"]
    B --> D["发现与通信"]
    C --> E["执行任务与关闭"]
    D --> F["实例地址与 RPC"]
```

[`RuntimeType`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/runtime.rs#L48-L109)区分由共享对象持有的运行时和外部传入的 Tokio 句柄。外部执行器的所有者要保证其生命周期覆盖这些任务。主执行器处理业务工作，辅助执行器可以负责后台活动。创建时若没有给出辅助执行器，这一路会创建单线程运行时。两组线程仍可能竞争同一组 CPU 核。

| 本机 echo 的选择 | 作用 | 部署变化 |
|---|---|---|
| file | 两进程读取同一发现目录 | 选用 etcd 后要核对租约与命名空间 |
| TCP | 传递调用和返回数据 | 换成 NATS 时要查对应请求配置 |
| ZMQ | 默认事件平面 | 回显本身不依赖 KV 事件，显式选择 NATS 时再检查订阅 |

## 从创建到第一次调用

{{< trace >}}
title: "端点何时才可被调用"
actors: ["服务进程", "运行时", "发现后端", "客户端"]
steps:
  - from: 0
    to: 1
    label: "准备运行时"
    detail: "本地执行器就绪后，分布式运行时建立所选后端。"
  - from: 0
    to: 1
    label: "服务 echo 端点"
    detail: "创建名称只得到逻辑对象，服务端还要运行处理函数并登记实例。"
  - from: 1
    to: 2
    label: "登记地址"
    detail: "发现后端可以提供这个实例的地址。"
  - from: 2
    to: 3
    label: "实例可见"
    detail: "客户端等待实例返回，仍须通过请求通道访问实际地址。"
  - from: 3
    to: 0
    label: "发送字符串"
    detail: "用一次真实调用检验处理函数和请求传输。"
{{< /trace >}}

源码从 [`DistributedRuntime::new`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/distributed.rs#L214-L245)进入。若服务端已经启动但客户端仍在等，检查的是[成员集合](/dynamo/02-runtime-layer/06-service-discovery/)。若能发现却收不到结果，沿[流的回程](/dynamo/02-runtime-layer/05-pipeline-architecture/)继续找。

## 关停时，先撤销哪一层

[本地运行时的关闭实现](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/runtime.rs#L342-L400)把开始关停、端点停止接单和主运行时取消分开。`shutdown_started` 是端点关闭令牌的子令牌，后者又是主取消令牌的子令牌。先取消子令牌允许服务表达“已经开始退出”，同时给旧工作留下收尾时间。

{{< stateboard >}}
title: "关闭信号走到哪里"
rows: ["阶段", "就绪状态", "端点", "主令牌"]
steps:
  - title: "正常服务"
    detail: "假设一个请求仍在处理。"
    cells: [["运行"], ["就绪"], ["接收请求"], ["有效"]]
    focus: [[1, 0], [2, 0]]
  - title: "准备退出"
    detail: "先撤销就绪，随后协调端点停止接单。"
    cells: [["关停开始"], ["未就绪"], ["准备关闭"], ["有效"]]
    focus: [[1, 0], [3, 0]]
  - title: "排空"
    detail: "等待受跟踪端点结束，主令牌仍保留，直到完成或达到关闭期限。"
    cells: [["等待"], ["未就绪"], ["不再接单"], ["有效"]]
    focus: [[2, 0], [3, 0]]
  - title: "拆除运行时"
    detail: "按实现继续取消主令牌。超时走到此处不代表所有请求成功。"
    cells: [["收尾"], ["未就绪"], ["关闭"], ["取消"]]
    focus: [[3, 0]]
{{< /stateboard >}}

[`DistributedRuntime::shutdown`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/distributed.rs#L543-L546) 还会通知发现客户端关闭。记录清理何时被其他进程看到，取决于使用的发现后端。单条请求取消则有自己的上下文，不能用全进程退出替代。
