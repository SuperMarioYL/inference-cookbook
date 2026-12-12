---
title: "Detokenizer"
weight: 4
description: "用“猫”的三个字节解释增量解码，区分已读 token、已确认文本和已发送字符。"
---

采样器得到一个 token ID，并不保证立刻多出一个可显示的字符。SGLang 把同一请求的历史解码状态留在 DetokenizerManager 中，下一次收到新 ID 时，可以带上尚未解完整的尾部再试。

## 一次只到一个字节

“猫”的 UTF-8 表示是十六进制的 E7、8C、AB。为讲清边界，假设一个教学分词器将它拆成三项，每项恰好贡献一个字节。实际模型也可能只用一个 token 表示整个字。

{{< mechanism "sglang-utf8-tail" >}}

用 Python 的增量解码器即可验证这个例子。这里模拟字节层面的行为，实际服务的 tokenizer 还处理特殊 token、空格和已有上下文。

```python
import codecs

decoder = codecs.getincrementaldecoder("utf-8")()
pieces = [decoder.decode(bytes([b])) for b in (0xE7, 0x8C, 0xAB)]
assert pieces == ["", "", "猫"]
assert decoder.decode(b"", final=True) == ""
print("".join(pieces))
```

## 没发出新字时，偏移能不能前进

[DecodeStatus](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/detokenizer_manager.py#L77-L101)按 rid 保存状态。`decode_ids` 中是 token ID，`surr_offset` 和 `read_offset` 标记 token 边界。`sent_offset` 计的是已经发出的字符。三种数量的单位不同。

| 本次增加 | 累计输入项 | 未完成请求的 read_offset | 本次可发送 | 累计已发字符 |
|---|---:|---:|---|---:|
| E7 | 1 | 0 | 空 | 0 |
| 8C | 2 | 0 | 空 | 0 |
| AB | 3 | 3 | 猫 | 1 |

表以没有先前文本的局部片段为起点。前两次若把已读位置推进到尾部，最后就只剩 AB，一个续字节不足以还原这个字。

```mermaid
flowchart TD
    A["收到一批新 ID"] --> B["按 rid 取历史状态"]
    B --> C{"请求已结束？"}
    C -->|是| F["裁剪停止串并发送尾部"]
    C -->|否| D{"新增文本完整且非空？"}
    D -->|是| G["提交文本并推进偏移"]
    D -->|否| H["保留 token 偏移"]
    H --> I["仅发未发送的可打印前缀"]
```

[构造两段解码输入](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/detokenizer_manager.py#L312-L343)时，可以将 `[surr_offset, read_offset)` 看作要带上的旧上下文。再把它与从 `surr_offset` 开始、覆盖新增输入的较长片段分别解码，扣掉上下文文字，得到可供判断的 `new_text`。

### 还有可打印的前缀怎么办

若未完成的请求得到非空文本且末尾没有替换字符“�”，就提交文本并推进两个 token 偏移。否则先保留原偏移。[0.5.23 的实现](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/detokenizer_manager.py#L393-L414)还会取出允许发送的可打印前缀。这个前缀可能为空，也可能有一部分文字已经可以先发。

为避免下次重复发送，程序记录 `pending = sent_offset - decoded_text_len`。假设曾经提前发出两个可打印字符，下一次完整解码又包含这两个字，就跳过前两个字符，只送剩余增量。前面“猫”的例子在最后一步之前 pending 一直为 0。

## 从调度批回到连接

{{< trace >}}
title: "同一请求跨越三次解码"
actors: ["调度器", "反分词器", "分词管理器"]
steps:
  - from: 0
    to: 1
    label: "R7 的第一项"
    detail: "为 R7 取得或创建 DecodeStatus。教学输入对应 E7。"
  - from: 1
    to: 2
    label: "空增量"
    detail: "尚不能发送一个完整的字，保留未提交的输入。"
  - from: 0
    to: 1
    label: "R7 的第二项"
    detail: "加入 8C，同一份状态参与本轮解码。"
  - from: 1
    to: 2
    label: "仍无新增文本"
    detail: "保持 token 偏移，等待下一批。"
  - from: 0
    to: 1
    label: "R7 的第三项"
    detail: "加入 AB，完整输入可以解码为猫。"
  - from: 1
    to: 2
    label: "文本增量"
    detail: "将该字符连同对应请求标识交给前端。前端按流协议决定怎样发给客户端。"
{{< /trace >}}

若收到的是已结束请求，[结束分支](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/detokenizer_manager.py#L416-L427)移除状态，按配置裁剪命中的停止串，再从已经发送的位置取剩余文本。排查“模型已经有输出，页面却不更新”时，依次查调度器输出节奏、可解码部分和[前端的等待事件](/sglang/02-core-architecture/05-tokenizer-manager/)。
