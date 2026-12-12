---
title: "输出处理"
weight: 5
description: "从按请求排列的采样 ID 到 SSE 增量，分清核心的停止条件与前端的字符串匹配。"
---

假设请求 R7 先后得到可解码为 h、i 的两个 token，用户想在屏幕上看到 hi。引擎核心处理的是 ID 和生成进度，前端负责把每条请求的新增 ID 解码成文本，HTTP 层再把文本写进对应连接。它们各有自己的结束条件。

## 从批次找到 R7 的一行

在 vLLM 0.33.0 中，[ModelRunnerOutput](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/outputs.py#L267-L282)用多个并行字段表示一个批次。读取时先找本批的行号，同一请求下一轮可能换行。

```python
req_ids = ["R8", "R7"]
req_id_to_index = {rid: i for i, rid in enumerate(req_ids)}
sampled_token_ids = [[31], [41]]
assert sampled_token_ids[req_id_to_index["R7"]] == [41]
```

41 是教学 ID，实际含义取决于分词器。每一行都是一个列表。普通生成通常得到一个 ID，投机验证可能提交多个。中间预填充也可能还没有新输出。

| 观察层 | 观察什么 | 说明 |
|---|---|---|
| 模型执行侧 | req_id_to_index、sampled_token_ids | 本轮哪一行属于 R7 |
| 调度器与 EngineCoreOutput | request_id、new_token_ids、finish_reason | 哪些 ID 被提交，请求是否已在核心结束 |
| 输出处理器 | 每请求反分词状态、停止原因、返回形式 | 哪些文本已经可以发送 |
| HTTP 聊天端点 | delta.content、finish_reason | 客户端看到哪一段新增内容 |

## 两个地方都可以结束生成

[调度器的 check_stop](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/utils.py#L98-L140)返回布尔值，并更新请求状态。沿普通文本路径看，先判断 EOS，再检查配置的停止 ID，然后检查最大上下文或输出长度。若同一个新 ID 既是停止 ID 又恰好达到长度上限，前面的停止判断已经返回。重复检测等其余条件单独处理。

[前端 OutputProcessor](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/output_processor.py#L818-L833)把新增 ID 交给反分词器，在文本层面检查停止字符串。假设要在 `END` 处停下且不把它显示出来，字符串可能被拆成多轮。为了避免先把 E 或 EN 发给用户又无法收回，[反分词器](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/detokenizer.py#L76-L90)会预留最长停止串长度减一的字符。

{{< stateboard >}}
title: "停止字符串跨越三轮"
rows: ["已解码", "可见累计", "待定尾部"]
steps:
  - title: "第一轮得到 hiE"
    detail: "只配置 END 且要求隐藏停止串，预留末尾两个字符。"
    cells: [["hiE"], ["h"], ["iE"]]
    focus: [[2, 0]]
  - title: "第二轮追加 N"
    detail: "尾部 EN 仍可能成为停止串，本次新增可发送文本为 i。"
    cells: [["hiEN"], ["hi"], ["EN"]]
    focus: [[1, 0], [2, 0]]
  - title: "第三轮追加 D"
    detail: "匹配 END 后裁掉停止串，已发送的 hi 不变。这里第一行显示裁剪前的候选。"
    cells: [["hiEND"], ["hi"], ["·"]]
    focus: [[0, 0], [1, 0]]
{{< /stateboard >}}

若前端先识别出终止条件而引擎还在运行，输出处理器会[记录需要取消的请求](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/output_processor.py#L869-L893)。因此 HTTP 的 stop 可能来自文本检查。核对时同时记录最后一个 ID 和停止原因。

## 不设停止字符串时，两次增量怎样送达

{{< trace >}}
title: "两个 token 写进同一个响应流"
actors: ["核心", "输出处理", "HTTP", "客户端"]
steps:
  - from: 0
    to: 1
    label: "R7 的首个 ID"
    detail: "调度器已经按 R7 的行取出第一个 ID。"
  - from: 1
    to: 2
    label: "解码出 h"
    detail: "前端找到 R7 的解码状态，得到第一段可发送文本。"
  - from: 2
    to: 3
    label: "发送 h"
    detail: "客户端将新内容追加到本地缓冲。"
  - from: 0
    to: 1
    label: "R7 的下一 ID"
    detail: "下一轮 R7 在批次中的行号可能改变。"
  - from: 1
    to: 2
    label: "解码出 i"
    detail: "仍然沿用 R7 的解码状态，只送新增部分。"
  - from: 2
    to: 3
    label: "发送 i"
    detail: "客户端现在累计得到了 hi。"
  - from: 2
    to: 3
    label: "结束事件"
    detail: "本例达到两个输出的长度上限，随后服务端结束这条流。"
{{< /trace >}}

下面是省略无关字段的 SSE 数据。使用[聊天端点](/vllm/04-code-walkthrough/01-entry-points/)时按事件边界解析，不要假设一次网络读取恰好对应一个 token。

```text
data: {"choices":[{"delta":{"content":"h"}}]}

data: {"choices":[{"delta":{"content":"i"}}]}

data: {"choices":[{"delta":{},"finish_reason":"length"}]}

data: [DONE]
```

当输入 token 只覆盖一个 UTF-8 字符的一部分时，反分词也可能暂时得不到新增文本。可以用[字节分片示例](/sglang/02-core-architecture/07-detokenizer/)理解这个现象。两种框架的具体状态字段各自独立。

[回到请求生命周期](/vllm/04-code-walkthrough/06-request-lifecycle/)，把首个模型结果、首个 HTTP 事件和首个非空文本分开计时。
