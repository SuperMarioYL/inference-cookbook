---
title: "OpenAI 兼容 API"
weight: 3
description: "对照普通回复、流式增量与后端扩展，在 Dynamo 聊天处理器中找到聚合位置。"
---

Dynamo 1.6.2 的聊天端点接受 OpenAI 风格的请求。已有客户端通常可以沿用消息和结果的基本结构，但可选参数、工具调用和扩展字段还依赖前端与模型后端。先用[已启动的本地模型](/dynamo/06-python-sdk/05-cli-tools/)验证最小的文本请求，再逐个添加选项。

## 一个 chat completion 的必要字段

```json
{
  "model": "Qwen/Qwen3-0.6B",
  "messages": [{"role": "user", "content": "什么是预填充？"}],
  "max_tokens": 64,
  "stream": false
}
```

本例显式选择已注册的模型并提供一条用户消息。`max_tokens` 和 `stream` 用于限定实验，不意味着所有请求都必须写出这两个可选字段。实际命令见[同一请求的两次发送](/dynamo/07-http-api-layer/01-rest-api-basics/)。

| 目的 | 标准字段或路径 | 核实方式 |
|---|---|---|
| 选模型 | `model` | 与 `GET /v1/models` 的可用 ID 对照 |
| 携带对话 | `messages` | 检查角色、内容格式和该模型聊天模板 |
| 获取完整回复 | `choices[0].message` | 普通文本场景读取其中的 content |
| 获取增量 | `choices[0].delta` | 只追加存在的内容，单独处理结束原因 |
| 查看是否截断 | `finish_reason` | 对照自然停止或长度上限，结合返回的用量 |

## 一份后端结果如何用于两种响应

在[该版本的 chat_completions 处理器](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/openai.rs#L3460-L3483)中，前端向引擎使用流式调用。客户端选择普通 JSON 时由处理器[聚合后端输出](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/openai.rs#L3831-L3850)。这里仅说明聊天处理器的这条路径。

{{< trace >}}
title: "关闭 stream 时，谁等待完整结果"
actors: ["客户端", "聊天处理器", "引擎"]
steps:
  - from: 0
    to: 1
    label: "stream = false"
    detail: "调用方希望得到完整回复。"
  - from: 1
    to: 2
    label: "提交模型输入"
    detail: "前端先检查服务与模型，再取得后端流。"
  - from: 2
    to: 1
    label: "增量 A"
    detail: "普通响应将 A 放在聚合状态中。流式客户端此时可能已经看到 A。"
  - from: 2
    to: 1
    label: "增量 B 与结束原因"
    detail: "处理器按输出协议合并内容并保存结束信息。"
  - from: 1
    to: 0
    label: "一份 JSON"
    detail: "普通客户端读取 message 中的完整内容。"
{{< /trace >}}

## 扩展字段如何核实

[请求类型](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/protocols/openai/chat_completions.rs#L80-L110)还允许 `nvext`。例如 `annotations` 表达请求哪些额外注解。字段能成功解析、所选后端实际产生注解、客户端能读取扩展信息是三件事。先保存不带扩展的请求，再只添加目标选项，核对服务器响应和实际输出字段。若两处都写了 `ignore_eos`，这个版本的类型说明规定顶层字段优先。

跨后端迁移时，保留基础文本调用作为对照。若普通回复正常、开启流式后只得到部分内容，继续检查[分帧和中途错误](/dynamo/07-http-api-layer/04-streaming-response/)。
