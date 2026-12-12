---
title: "流式响应处理"
weight: 4
description: "用 fetch 发出流式 POST，处理跨分块事件、无文本增量、终止标记和断开。"
---

向 `/v1/chat/completions` 发出 `stream: true` 的请求，HTTP 返回 200 时，模型可能还没有给出一个可见字符。要把增量还原成答案，客户端须先拼完整的 SSE 事件，再读取其中的文本。这里用 [单机示例](/dynamo/06-python-sdk/05-cli-tools/)的模型与端口，限定为单个文本候选。

## 从网络事件还原模型输出

以下是便于阅读而只保留相关字段的响应片段。空行结束一个事件。以冒号开头的是注释，可以只承担保活作用。

```text
data: {"choices":[{"delta":{"role":"assistant"}}]}

: keep-alive

data: {"choices":[{"delta":{"content":"你"}}]}

data: {"choices":[{"delta":{"content":"好"},"finish_reason":"stop"}]}

data: [DONE]

```

{{< stateboard >}}
title: "一次读取未必得到一个完整事件"
rows: ["读取", "解析器保留", "已发文字"]
steps:
  - title: "读到半段"
    detail: "第一个事件只有角色，随后是注释。网络读取停在第二个数据事件中间，不能对残片调用 JSON.parse。"
    cells: [["角色和半段数据"], ["残片"], ["·"]]
    focus: [[1, 0]]
  - title: "第二次读取"
    detail: "拼上余下内容及空行，才能解析出第一个可见增量。"
    cells: [["补齐第一字"], ["·"], ["你"]]
    focus: [[2, 0]]
  - title: "最后一次读取"
    detail: "同一批字节可含好几个事件。依次取出好和结束标记，最终文本为你好。"
    cells: [["好和结束标记"], ["·"], ["你好"]]
    focus: [[0, 0], [2, 0]]
{{< /stateboard >}}

## 在浏览器中发出 POST 请求

[原生 EventSource 的初始化选项](https://html.spec.whatwg.org/multipage/server-sent-events.html#the-eventsource-interface)只包含 `withCredentials`，不能设置这里的 POST 方法与 JSON 请求体。可在与前端同源的浏览器页面控制台中运行下面的代码，模型名以 `/v1/models` 返回值为准。若应用与 API 不同源，需要使用部署中已允许的访问路径。

```javascript
async function consumeChat(body, onText) {
  // TextDecoderStream 会保留跨网络分块的 UTF-8 字节。
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  let data = [];
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("响应已断开，未收到 [DONE]");
      pending += value;
      let end;
      // 此处读取 Dynamo 常用的 LF 或 CRLF 行结束符。
      while ((end = pending.indexOf("\n")) >= 0) {
        const line = pending.slice(0, end).replace(/\r$/, "");
        pending = pending.slice(end + 1);
        if (line === "data" || line.startsWith("data:")) {
          data.push(line.slice(5).replace(/^ /, ""));
        }
        if (line !== "" || data.length === 0) continue;
        const payload = data.join("\n");
        data = [];
        if (payload === "[DONE]") return;
        if (!payload) continue;
        const chunk = JSON.parse(payload);
        if (chunk.error) {
          throw new Error(chunk.error.message ?? JSON.stringify(chunk.error));
        }
        const text = chunk.choices?.[0]?.delta?.content;
        if (text) onText(text);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function ask(signal) {
  const response = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      model: "Qwen/Qwen3-0.6B",
      messages: [{role: "user", content: "什么是预填充？"}],
      max_tokens: 64,
      stream: true
    }),
    signal
  });
  if (!response.ok) throw new Error(await response.text());
  let answer = "";
  await consumeChat(response.body, text => {
    answer += text;
    console.log(text);
  });
  return answer;
}

const controller = new AbortController();
ask(controller.signal).then(console.log).catch(console.error);
```

这段程序处理上面使用的文本流格式。它不会拼接工具调用参数或多候选结果。观察浏览器网络面板中的请求方法和响应正文。如模型先输出其他字段，接收第一帧与收到首段 `content` 的时刻会不同。生成期间执行 `controller.abort()` 可以检验主动取消，已经打印的文字只能算部分结果。

## 服务端怎样结束一次流

[聊天处理器](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/openai.rs#L3464-L3485)将模型输出组织为事件，连接监控区分正常结束、错误和客户端断开。可从 [disconnect.rs](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/llm/src/http/service/disconnect.rs#L556-L675) 跟踪结束逻辑。

| 发生时刻 | 客户端可见的现象 | 应做的判断 |
|---|---|---|
| 尚未开始流 | 非成功 HTTP 状态和错误体 | 请求未成功建立，保存状态和原因 |
| 正常结束 | 文本增量、结束原因及 `[DONE]` | 按 finish_reason 区分自然停止和长度上限 |
| 已经开始发送，后端报错 | 此版可返回结构化错误帧再发 `[DONE]` | 先检查错误帧，单凭终止标志不足以判断成功 |
| 中途断开 | 流提前结束或读取失败 | 保留部分内容，区分主动取消与意外关闭 |

## 慢客户端把等待留在哪里

下面用一个容量为 2 的教学队列说明背压。队列大小只为演示，实际部署还会有运行时和网络缓冲。

{{< stateboard >}}
title: "容量为 2 时，C 何时能写入"
rows: ["队列", "空位", "待写"]
steps:
  - title: "A 到达"
    detail: "客户端还没有开始读。"
    cells: [["A", "·"], ["1", "·"], ["·", "·"]]
    focus: [[0, 0], [1, 0]]
  - title: "B 填满队列"
    detail: "C 还在队列外等待。"
    cells: [["A", "B"], ["0", "·"], ["C", "·"]]
    focus: [[0, 1], [2, 0]]
  - title: "读走 A"
    detail: "B 变成队首，C 有机会占用刚空出的槽。"
    cells: [["B", "·"], ["1", "·"], ["C", "·"]]
    focus: [[0, 1], [1, 0]]
  - title: "C 写入"
    detail: "现在队列再次占满。下一个写入仍须等待客户端继续读取。"
    cells: [["B", "C"], ["0", "·"], ["·", "·"]]
    focus: [[0, 1], [1, 0]]
{{< /stateboard >}}

有界队列限制的是这一处的积压。要确定慢在哪里，同时记录后端产生下一项、前端取到该项和客户端完成解析的时间。还可对照[取消传播设计](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/fault-tolerance/request-cancellation-architecture.md)检查断开后在途请求何时释放。
