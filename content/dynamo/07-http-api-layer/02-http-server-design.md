---
title: "HTTP Server 设计"
weight: 2
description: "从进程存活到模型就绪，解释为何服务能接收 HTTP 请求却仍不能完成模型生成。"
---

启动 frontend 后，`/health` 返回 200，`/v1/models` 却不含目标模型。这两个结果可以同时成立。前端已经接受 HTTP 连接，但模型还可能没有注册，或者当前发现目录里没有可用实例。

## 从 Python 启动到 Rust 服务

[Python 入口](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/components/src/dynamo/frontend/main.py)负责启动和配置前端。进入 [`HttpService`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/service_v2.rs#L732-L756) 后，再看传入的监听设置、共享状态、路由和模型管理。这里使用 Dynamo 1.6.2 的默认 HTTP 端口 8000。若设置了 `DYN_HTTP_PORT` 或容器端口映射，客户端按实际映射访问。

```mermaid
flowchart TB
    H["前端监听 HTTP"] --> R["路由表"]
    R --> Q["查询模型"]
    R --> C["聊天请求"]
    Q --> M["当前模型目录"]
    C --> M
    D["发现更新"] --> M
```

箭头表示依赖关系。即使已经注册了聊天路由，查找某个模型时仍可能没有可用的引擎。可以先读[路由装配](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/service_v2.rs#L1438-L1484)，再看[聊天入口的就绪检查](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/openai.rs#L3464-L3492)与[模型列表的实现](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/openai.rs#L4696-L4728)。

## 两名 worker 服务同一个模型

假设是聚合部署，W1 和 W2 都能独立服务 M。两名 worker 登记时，模型列表里可以只有一个模型名。W1 离场以后，W2 仍然能够生成。不能用模型名出现的次数代替实例数。分离部署还要核对必要的 P 和 D 角色是否齐全。

| 检查 | 能看到的事实 |
|---|---|
| `GET /live` | 进程能否响应存活探针 |
| `GET /health` | 前端就绪状态与已发现的 endpoints、instances |
| `GET /v1/models` | 前端模型目录中的名称 |
| `GET /v1/models/<model>/ready` | 未知模型返回 404，已知但不可服务返回 503，满足就绪条件返回 200 |
| 一次真实聊天 | 模板、分词、模型生成和响应路径能否协同完成 |

模型就绪检查不会替你执行一次推理，也不保证每个副本和每条 KV 事件都已到位。诊断未就绪时保留响应正文里的 `reason` 和 `namespaces`。

## 关闭前端后，旧连接为什么还在返回

{{< stateboard >}}
title: "Frontend 如何排空一个已接受的请求"
rows: ["阶段", "存活探针", "健康探针", "R7"]
steps:
  - title: "运行中"
    detail: "假设 R7 已经进入生成，新的请求仍可到达。"
    cells: [["运行"], ["200"], ["200"], ["生成中"]]
    focus: [[3, 0]]
  - title: "排空"
    detail: "开始排空时健康探针返回 503，使上游可以撤走新流量。已进入的 R7 仍有机会输出。"
    cells: [["排空"], ["200"], ["503"], ["继续生成"]]
    focus: [[1, 0], [2, 0], [3, 0]]
  - title: "停止"
    detail: "例中 R7 在期限内完成。若等待超时也会继续关闭，此时不能推断所有旧请求都成功。"
    cells: [["停止"], ["503"], ["503"], ["已完成"]]
    focus: [[1, 0], [3, 0]]
{{< /stateboard >}}

上图表示仍能获得探针响应时的状态。服务完全退出后，客户端可能直接连接失败。对照[版本健康检查契约](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/reference/observability/health-checks.mdx)与[运行时关停过程](/dynamo/02-runtime-layer/03-runtime-design/)，分别记录开始排空和最后一项写回的时刻。
