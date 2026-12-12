---
title: "请求处理流程"
weight: 6
description: "从模板与采样选项跟踪到模型输出、字符缓冲、SSE 增量和停止条件。"
---

客户端送来一条消息，worker 已经产出若干 token ID，HTTP 连接却还没有显示一个字。一次模型输出与一次网络写回不必一一对应。要定位停顿，先分清模板和分词、模型执行、增量解码这三个环节。

## 请求如何被组织成输入

假设沿用[单机示例](/dynamo/06-python-sdk/05-cli-tools/)中的 Qwen 模型，`messages` 只含一句“你好”，`max_tokens` 设成 16，`stream` 为 true。不同集成可以把预处理放在不同进程里。下面按数据依赖画，不要求它们按图中位置运行在独立进程里。

```mermaid
flowchart TB
    M["消息与角色"] --> T["聊天模板"]
    T --> I["输入 ID"]
    P["请求参数"] --> S["采样和停止选项"]
    I --> B["后端输入"]
    S --> B
    B --> W["选中的 worker"]
```

模型模板还可能加入系统文本、特殊标记和角色分隔符。要判断能否复用前缀，应比对实际输入 ID。`max_tokens` 限制本次生成的长度，`stream` 决定客户端怎样收到结果。模型支持的采样选项以当前后端为准。

## 从 token ID 到第一段文字

下面用三个字节 `E4 BD A0` 表示 UTF-8 字符“你”，假设解码器分两次拿到这些字节。它们是说明字符边界的字节，不能据此反推该模型的实际分词 ID。

{{< stateboard >}}
title: "增量解码只发新增文字"
rows: ["新字节", "暂存", "本次发送", "客户端累计"]
steps:
  - title: "第一段还不完整"
    detail: "E4 BD 还缺一个字节，立即输出会产生错误的字符。"
    cells: [["E4 BD"], ["E4 BD"], ["·"], ["·"]]
    focus: [[1, 0]]
  - title: "补齐字符"
    detail: "收到 A0 后可以解出“你”，此前暂存的字节随之消费。"
    cells: [["A0"], ["·"], ["你"], ["你"]]
    focus: [[2, 0], [3, 0]]
  - title: "继续下一字"
    detail: "E5 A5 BD 对应“好”。累计文本是“你好”，本次只发送新出现的“好”。"
    cells: [["E5 A5 BD"], ["·"], ["好"], ["你好"]]
    focus: [[2, 0], [3, 0]]
{{< /stateboard >}}

若设置了自定义停止串，还要考虑跨片段匹配。例如终止串是 `END`，当前只看见 `EN` 时，无法断定下一项会不会补成完整终止串。是否保留停止串及由哪一层检查，须核对所用的引擎和参数。

## 返回同一条连接

{{< trace >}}
title: "模型完成和客户端结束不是同一时刻"
actors: ["引擎", "解码阶段", "前端", "客户端"]
steps:
  - from: 0
    to: 1
    label: "输出第一批 ID"
    detail: "解码阶段可能先积累暂时不可见的字符片段。"
  - from: 0
    to: 1
    label: "补齐 ID"
    detail: "累计内容现在已有可发送文本。"
  - from: 1
    to: 2
    label: "只送新增文本"
    detail: "将尚未写过的部分送回前端，不重复此前的可见片段。"
  - from: 2
    to: 3
    label: "写 SSE 事件"
    detail: "外部连接的事件可能还要经过缓冲与网络拆分。"
  - from: 0
    to: 2
    label: "转交结束原因"
    detail: "示意省略中间适配层。模型可能自然停止或达到生成上限。"
  - from: 2
    to: 3
    label: "终止响应"
    detail: "前端结束本次流。检查终止前是否已有错误帧。"
{{< /trace >}}

服务端若有结果而客户端无增量，请按同一调用对齐模型第一项、首次可见文本、HTTP 首次有效事件和客户端读取时刻。再读[如何处理跨分块的 SSE](/dynamo/07-http-api-layer/04-streaming-response/)与 [Dynamo 系统架构](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md)。
