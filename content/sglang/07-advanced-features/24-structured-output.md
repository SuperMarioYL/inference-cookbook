---
title: "结构化输出"
weight: 1
description: "用只能输出 true 或 false 的小词表，演示语法怎样屏蔽不合法的 token，再验证原生 API 和 JSON Schema。"
---

要让程序接收 JSON 布尔值，合法答案只有 `true` 和 `false`。模型给了 `True`、解释性文字或只生成一半，程序都不能按这个要求直接使用。结构化输出把语法限制放进每一次采样，让仍然可以完成合法答案的候选继续参与。

## 一个 token 能跨过几个字符

先用字符描述允许的语言。第一个字符可以为 t 或 f，读到 t 后只能接 r，读到 tr 后只能接 u。但是词表中的一项可能一次解出多个字符。此时不能只看它的首字母。

{{< stateboard >}}
title: "读到 tr 后哪些片段能接上"
rows: ["候选", "拼接结果", "能否继续", "可否结束"]
steps:
  - title: "考察完整片段"
    detail: "当前前缀为 tr。假设词表恰好有这三项，分别尝试拼接。"
    cells: [["u", "ue", "ux"], ["tru", "true", "trux"], ["·", "·", "·"], ["·", "·", "·"]]
    focus: [[1, 0], [1, 1], [1, 2]]
  - title: "排除非法项"
    detail: "u 和 ue 都能使结果成为合法答案的前缀。ux 的第二个字符已经走不通。"
    cells: [["u", "ue", "ux"], ["tru", "true", "trux"], ["可选", "可选", "屏蔽"], ["·", "·", "·"]]
    focus: [[2, 0], [2, 1], [2, 2]]
  - title: "提交一个 token"
    detail: "若选 u 还须继续生成 e。若选 ue，一次就能走完两个字符并到达可结束的位置。"
    cells: [["u", "ue", "ux"], ["tru", "true", "trux"], ["可选", "可选", "屏蔽"], ["否", "是", "否"]]
    focus: [[3, 0], [3, 1]]
{{< /stateboard >}}

以下只处理两个确定的字符串，词表也刻意缩小。真实的语法后端还需处理 tokenizer 的字节边界、特殊 token 和复杂结构。

```python
valid = ("true", "false")
pieces = ["u", "ue", "ux"]
scores = [1.0, 2.0, 8.0]
prefix = "tr"
allowed = [any(word.startswith(prefix + p) for word in valid) for p in pieces]
masked = [score if ok else float("-inf") for score, ok in zip(scores, allowed)]
picked = max(range(len(masked)), key=masked.__getitem__)
assert allowed == [True, True, False]
assert prefix + pieces[picked] == "true"
```

最高分 8.0 属于非法项，它在掩码后无法入选。若应用要求输出的布尔值还要对应某个事实，得继续校验答案本身，格式约束不负责判断事实。

## 用原生接口验证

在[快速开始](/sglang/01-getting-started/02-quick-start/)的本机文本服务上，先确认已启用支持正则的语法后端。原生 `/generate` 通过 sampling_params 传递约束。

```bash
curl -fsS http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Is two plus three five? Answer true or false.","sampling_params":{"regex":"(true|false)","max_new_tokens":16,"temperature":0}}'
```

检查返回对象的 text 和结束原因。若达到长度上限或中途断开，前缀可能仍是半个值。即便前缀一直合法，也要等完整结果再解析。

## 约束一个 JSON 对象

下面使用 OpenAI 兼容入口，让响应只含一个布尔字段。模型名应与服务公布的名称一致。

```python
from openai import OpenAI
import json

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="EMPTY")
schema = {
    "type": "object",
    "properties": {"answer": {"type": "boolean"}},
    "required": ["answer"],
    "additionalProperties": False,
}
reply = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "Is two plus three five?"}],
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "check_sum", "schema": schema},
    },
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    temperature=0, max_tokens=64,
)
choice = reply.choices[0]
assert choice.finish_reason == "stop"
obj = json.loads(choice.message.content)
assert set(obj) == {"answer"} and type(obj["answer"]) is bool
print(obj["answer"])
```

## 请求为何可能在前向前等待

[GrammarManager](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/constrained/grammar_manager.py#L148-L197)根据约束和请求条件建立语法键，查询可用对象。若需要等待编译，调度器会在后续轮次取回就绪请求。[XGrammar 后端](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/constrained/xgrammar_backend.py#L97-L137)按当前状态填充词表掩码，应用于 logits，并在提交 token 后更新状态。

比较首次与重复请求时分别记录语法准备、首轮准入和采样耗时。模型输入的 KV 命中与语法编译缓存是两件事。[固定版本的 JSON、正则和 EBNF 示例](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/structured_outputs.mdx)列出了不同接口的字段。
