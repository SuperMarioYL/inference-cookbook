---
title: "错误处理"
weight: 5
description: "结合 HTTP 状态、SSE 错误帧和请求生命周期指标，区分提前拒绝、流中失败与主动取消。"
---

一次请求失败后，第一件事是看 HTTP 响应头是否已经发出。连接还没开始返回内容时，前端可以选择合适的 HTTP 状态码。一旦流式响应已经开始，客户端可能看见 200 和一部分文本，随后才收到错误。

## 按最后一个成功步骤排查

| 最后看到什么 | 接下来检查什么 |
|---|---|
| HTTP 错误状态和正文 | 保存请求 ID、状态和公开错误信息，核对模型、输入与限额 |
| 200 与部分 SSE 事件 | 检查是否出现结构化错误帧，再查终止事件是否到达 |
| 连接突然消失 | 区分用户主动中止、代理断开和后端异常，核对取消传播 |
| 正常终止并带 length | 模型达到了长度限制，先查采样和输出预算 |

[错误分类与 HTTP 映射](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/error.rs#L20-L87)由前端决定。以该版本为例，无效请求可映射为 400，未找到为 404，限流为 429，服务暂不可用为 503。容量耗尽走单独的过载状态配置 `DYN_HTTP_OVERLOAD_STATUS_CODE`，默认 529。网关和部署配置还可能改变客户端实际观察到的状态。

## 200 之后的失败

设 R7 开启流式响应并已经收到 A。若引擎随后返回可识别的错误，前端可以把错误作为一帧写出，再结束这条流。若连接本身中断，连错误帧也可能无法交付。

{{< trace >}}
title: "R7 收到 A 后出错"
actors: ["调用方", "前端", "后端"]
steps:
  - from: 0
    to: 1
    label: "发起 R7"
    detail: "前端接纳请求，开始记录该请求的生命周期。"
  - from: 1
    to: 2
    label: "提交生成"
    detail: "后端开始工作。"
  - from: 2
    to: 1
    label: "增量 A"
    detail: "此时第一项已经产生。"
  - from: 1
    to: 0
    label: "200 和 A"
    detail: "HTTP 状态已经确定，接下来的错误不能改写为另一份 HTTP 响应。"
  - from: 2
    to: 1
    label: "后端错误"
    detail: "前端将本次结果计为失败，保留诊断信息。"
  - from: 1
    to: 0
    label: "错误帧与结束事件"
    detail: "示例假设外部连接仍可写。收到终止标识也需检查之前是否有错误。"
{{< /trace >}}

[断开监控与失败结束](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/disconnect.rs#L607-L677)和[流式客户端](/dynamo/07-http-api-layer/04-streaming-response/)可一起阅读。断开后，客户端已经读到的 A 只能当作部分结果。

## 在途数为什么回到零

下表只考虑一条已被前端接纳的请求，假设没有其他流量。每行是独立的一次实验。

| 结局 | 接纳前 | 执行中 | 清理后 | 额外证据 |
|---|---:|---:|---:|---|
| 正常完成 | 0 | 1 | 0 | 结束原因和完整响应 |
| 执行期失败 | 0 | 1 | 0 | 错误类型与后端记录 |
| 客户端取消 | 0 | 1 | 0 | 前端取消记录、worker 是否收到信号 |

在途数下降代表生命周期已经结束，成功率要另看结局。运行[单机前端](/dynamo/06-python-sdk/05-cli-tools/)后，可以在启用了指标路由的服务上核实当前导出的名称。

```bash
curl -fsS http://127.0.0.1:8000/metrics |
  grep -E '^dynamo_frontend_(active_requests|requests_total|model_cancellation_total)'
```

[指标目录](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/reference/observability/metrics-catalog.mdx)推荐使用 `dynamo_frontend_active_requests`。旧名 `dynamo_frontend_inflight_requests` 保留作兼容。短请求可能在两次抓取中间结束，单次抓取看不到上表的完整变化。若用户取消后设备活动仍持续，还要看[引擎是否真正处理了停止信号](/dynamo/02-runtime-layer/05-pipeline-architecture/)。
