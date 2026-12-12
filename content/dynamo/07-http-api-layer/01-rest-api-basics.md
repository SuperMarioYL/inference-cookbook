---
title: "REST API 基础"
weight: 1
description: "用同一组聊天参数比较完整 JSON 与 SSE 响应，区分服务存活、模型可见和生成完成。"
---

假设[单机部署](/dynamo/06-python-sdk/05-cli-tools/)已经在 `127.0.0.1:8000` 为 `Qwen/Qwen3-0.6B` 提供服务。我们将同一条聊天请求分别发两次，只改变 `stream`，观察客户端何时能看到回复。

## 先确认服务和模型

```bash
base=http://127.0.0.1:8000
curl -sS -i "$base/health"
curl -sS -i "$base/v1/models"
```

`GET /health` 返回前端状态，检查正文的实例列表。`GET /v1/models` 用于读取模型 ID。若部署改了服务名，下面 JSON 的 `model` 也要跟着改。`POST /v1/chat/completions` 才会提交聊天生成。它接收消息列表，不要把只含纯文本 prompt 的请求体直接搬过来。

## 一次拿完整答案，或边生成边读

```bash
curl -sS -i "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"什么是预填充？"}],"max_tokens":64,"stream":false}'

curl -sS -i -N "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"什么是预填充？"}],"max_tokens":64,"stream":true}'
```

`-i` 显示响应头，`-N` 关闭 curl 的输出缓冲。以下用 A、B 两个可见片段示意返回方式，两次独立生成的具体措辞可能不同。

{{< stateboard >}}
title: "一次请求两种返回方式"
rows: ["引擎进度", "普通响应", "流式响应"]
steps:
  - title: "收到首段"
    detail: "普通响应等待剩余结果。开启流式响应后，前端已可以写出可见增量 A。"
    cells: [["A"], ["等待"], ["A"]]
    focus: [[2, 0]]
  - title: "收到第二段"
    detail: "普通路径在前端聚合 AB，流式路径此次只发 B。"
    cells: [["AB"], ["聚合中"], ["B"]]
    focus: [[1, 0], [2, 0]]
  - title: "正常结束"
    detail: "普通路径给出完整 JSON，流式路径在结束原因后还会给出终止事件。"
    cells: [["结束"], ["返回 AB"], ["[DONE]"]]
    focus: [[1, 0], [2, 0]]
{{< /stateboard >}}

## 收到之后看什么

普通响应读取 `choices[0].message.content`。流式响应由空行分隔一连串事件，读取 `choices[0].delta.content` 的可见增量并依次拼接。只有角色、用量或结束原因的项可以没有文本。一次网络读取不保证恰好一个事件，更不能把事件数量当成生成 token 数。

温度和采样策略影响候选项分布。即便选择贪婪采样，也不要把跨设备、版本和批次的文字逐字一致当作 HTTP 连通性的判据。先核对状态、模型 ID、响应结构和结束原因，再研究生成内容。

浏览器要提交带 JSON 的 POST，可参考[使用 fetch 处理增量](/dynamo/07-http-api-layer/04-streaming-response/)。如果收到的是错误体，先判断[错误发生在哪个阶段](/dynamo/07-http-api-layer/05-error-handling/)。[Dynamo 1.6.2 健康检查](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/reference/observability/health-checks.mdx)
