---
title: "不同后端怎样接入同一个 Dynamo 服务"
weight: 3
description: "沿一条聊天消息查看前端、路由器与后端的输入，说明不同版本和连接器的边界。"
---

Dynamo frontend 对聊天请求提供统一的 HTTP 入口，worker 加载指定后端并负责模型执行。路由、发现与请求流可以复用。模型支持的采样功能、输入表示、KV 布局以及 P/D 交接协议仍由后端决定。

## 先核对镜像，再选择示例

| Dynamo 1.6.2 的 CUDA 13 运行时 | 复现时核对什么 |
|---|---|
| vLLM | 上游运行时镜像固定在 0.31.0。使用这个版本的参数、模型支持与 `NixlConnector` 交接协议。 |
| SGLang | 此版运行时采用 0.5.21。分离部署使用 SGLang bootstrap 等信息协调，时序与 vLLM 的同步 prefill 交接不同。 |
| TensorRT-LLM | 通过其 runtime 和适配层运行，P/D 传播后端自己的 opaque state。确认模型与硬件满足实际配方。 |

这三行是可选的后端组合。一次普通聚合调用只交给为该模型注册、此次被选中的实例。下面以选中 vLLM 为例，SGLang 与 TensorRT-LLM 不会各自收到这条输入的副本。

{{< trace >}}
title: "一条聊天消息怎样落到被选中的实例"
actors: ["调用方", "前端", "路由器", "vLLM"]
steps:
  - from: 0
    to: 1
    label: "消息与模型名"
    detail: "例如用户输入“你好”，max_tokens 为 16。聊天模板还可能加入角色和生成标记。"
  - from: 1
    to: 2
    label: "分词后的输入"
    detail: "假设本次走前端分词路径。查询依据是实际 token 序列，不能只比较屏幕上的两个汉字。"
  - from: 2
    to: 1
    label: "选定 worker"
    detail: "可用实例与后端配置决定实际候选。"
  - from: 1
    to: 3
    label: "输入和采样选项"
    detail: "把模型输入及最多生成 16 个 token 的约束送入本地引擎。"
  - from: 3
    to: 1
    label: "返回结果项"
    detail: "前端按客户端协议组织响应。"
  - from: 1
    to: 0
    label: "返回 choices"
    detail: "同一公开 API 可以连接不同后端，实际能力仍取决于后端与模型。"
{{< /trace >}}

## 比较同一请求在三个边界的表示

对于带有系统指令的聊天消息，前端先按模型模板组织文本。路由器使用 token 或相应元信息选择实例，worker 再准备本地执行参数。模板一变，输入 ID 和可复用的前缀长度都可能改变。

P 完成预填充后，vLLM 后端会传递远端块与连接信息。SGLang 后端使用 bootstrap 信息来协调。两种后端的 D 都需要可读的 KV，开始等待和启动传输的时机各有不同。

## 自定义 worker 从什么接口开始

从自定义 endpoint 开始，可以先运行[收发字符串的 echo 服务](/dynamo/06-python-sdk/03-service-decorators/)，用 client 观察注册与流式返回。接入 LLM frontend 时，还要实现对应的输入输出协议并注册模型。

[镜像版本](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/container/context.yaml) · [后端交接协议](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/disaggregated-serving.md) · [运行时自定义端点](https://github.com/ai-dynamo/dynamo/tree/v1.6.2/examples/custom_backend/hello_world)
