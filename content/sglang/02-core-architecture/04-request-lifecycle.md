---
title: "跟踪一次流式生成"
weight: 1
description: "从一条开启 stream 的聊天请求核对分词、设备首个 ID、两个可见增量和流结束边界。"
---

沿用[快速开始](/sglang/01-getting-started/02-quick-start/)的本机服务。把 `stream` 打开，并让客户端关闭输出缓冲。为便于观察多次增量，这次请模型写一句话。

```bash
curl -NfsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"用一句话描述春天。"}],"temperature":0,"stream":true,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 从分词结果到运行批次

用 R7 指代这条请求。HTTP 响应中的标识和进程内部使用的标识可能经过封装，在入口记录二者的映射。之后按同一请求的输入长度、执行轮次和输出序号核对。

{{< trace >}}
title: "R7 在哪里进入设备批次"
actors: ["前端", "调度器", "前缀树", "执行侧"]
steps:
  - from: 0
    to: 0
    label: "渲染模板"
    detail: "将 messages 转成文本与输入 ID。TokenizerManager 保存等待状态。"
  - from: 0
    to: 1
    label: "投递输入"
    detail: "TokenizedGenerateReqInput 进入调度侧，调度器维护自己的 Req。"
  - from: 1
    to: 2
    label: "查已有前缀"
    detail: "可复用部分减少本次需要追加的输入，但不能替代准入检查。"
  - from: 2
    to: 1
    label: "返回匹配"
    detail: "调度器结合前缀长度、可用请求行和剩余预算决定是否选入。"
  - from: 1
    to: 3
    label: "提交批次"
    detail: "R7 进入 ScheduleBatch，执行侧按 ForwardBatch 描述的位置与索引做前向。"
  - from: 3
    to: 1
    label: "交回模型结果"
    detail: "调度器按请求更新进度。若长提示还没算完，这一步可以没有可见输出。"
{{< /trace >}}

### 关键数据结构

| 阶段 | 数据结构 | 说明 |
|------|----------|------|
| HTTP 层 | `GenerateReqInput` | 用户请求 |
| Tokenizer | `TokenizedGenerateReqInput` | 内部请求 |
| Scheduler | `Req` | 调度请求 |
| Scheduler | `ScheduleBatch` | 调度批次 |
| ModelRunner | `ForwardBatch` | 前向批次 |
| Scheduler | `BatchTokenIDOutput` | Token 输出 |
| Detokenizer | `BatchStrOutput` | 文本输出 |

## 客户端如何收到文本

假设两次可见增量分别是“春”和“天”。每次增量可能由多个 token 组成。也可能某次模型执行没有带来可发送的文字。下面省去空事件。

{{< trace >}}
title: "两次增量如何回到连接"
actors: ["调度器", "反分词器", "前端", "客户端"]
steps:
  - from: 0
    to: 1
    label: "第一批 ID"
    detail: "调度器把包含 R7 的输出交给反分词器。"
  - from: 1
    to: 2
    label: "春"
    detail: "反分词器依据 R7 的历史解码出第一段。"
  - from: 2
    to: 3
    label: "第一个文本事件"
    detail: "HTTP 前端把非空 delta 写到 R7 的连接。"
  - from: 0
    to: 1
    label: "第二批 ID"
    detail: "再次收到 R7 的一批 ID，沿用同一份解码状态。"
  - from: 1
    to: 2
    label: "天"
    detail: "反分词器把这次的新增文本送回前端。"
  - from: 2
    to: 3
    label: "第二个文本事件"
    detail: "客户端追加天，已累计得到春天。"
  - from: 2
    to: 3
    label: "结束"
    detail: "最后的选择项说明结束原因，随后连接收到结束标记。"
{{< /trace >}}

下面是简化的聊天事件，省略了请求 ID 等字段。网络的一次 read 可能只包含半个事件，也可能包含多个事件。应先组装 SSE 事件，再提取内容。

```text
data: {"choices":[{"delta":{"content":"春"}}]}

data: {"choices":[{"delta":{"content":"天"}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

## 从最后一次推进处查起

首个 HTTP 事件可能只有角色信息。若关心用户能看到文字的等待时间，就记录发出请求到首个非空文本的间隔。再把它与设备首次产出 ID、反分词首次产生文字的时刻区分开。

相同提示再次发送时，缓存和预热都可能影响耗时。检查[实际设备命中](/sglang/03-memory-cache/10-radix-attention/)，然后看[首轮准入](/sglang/02-core-architecture/06-scheduler-deep-dive/)。若本地 curl 已及时收到而页面没有更新，再查代理或客户端的缓冲策略。

[TokenizerManager](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py) · [Scheduler](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py) · [DetokenizerManager](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/detokenizer_manager.py)
