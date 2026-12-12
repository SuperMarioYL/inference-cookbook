---
title: "LoRA 支持"
weight: 2
description: "从一组两维输入算出不同 LoRA 增量，区分已加载适配器、同批上限和请求路由。"
---

A 和 C 使用同一个代码适配器，B 使用对话适配器。三条请求可以共享一份基座权重。A 和 C 即使用同一套附加参数，它们的输入向量不同，额外得到的数值通常也不同。

## 一层怎样叠加低秩增量

沿用行向量记法。输入 x 宽度 d，输出宽度 k。基座矩阵 W 为 d×k。用两个小矩阵 U 和 V 表示一个适配器，形状分别是 d×r、r×k，其中 r 是秩。

$$
y=xW+s(xU)V
$$

s 是缩放系数，普通 LoRA 常用 alpha/r。实际权重文件可能按转置方向保存，读实现时先核对各矩阵的输入轴。两份小矩阵共有 r(d＋k) 个参数。若 d=k=4096、r=16，新增 131072 个参数，而一个完整矩阵有 16777216 个。

## 同批的不同请求怎样选权重

用一个两维输入、单维输出的例子。W 为 [1,1] 的列向量。代码适配器额外加输入第一项的两倍，对话适配器加第二项的三倍。

{{< stateboard >}}
title: "混合批里的适配器选择"
rows: ["请求", "输入", "适配器", "基座", "增量", "结果"]
steps:
  - title: "三行共享基座"
    detail: "三行都先把输入两项相加。A 和 C 选择同一个 code 适配器。"
    cells: [["A", "B", "C"], ["1 与 2", "2 与 1", "3 与 1"], ["code", "chat", "code"], ["3", "3", "4"], ["·", "·", "·"], ["·", "·", "·"]]
    focus: [[3, 0], [3, 1], [3, 2]]
  - title: "分组计算增量"
    detail: "A 与 C 各取自己的第一项乘 2。B 取第二项乘 3。两份 code 输入共用参数但得到不同增量。"
    cells: [["A", "B", "C"], ["1 与 2", "2 与 1", "3 与 1"], ["code", "chat", "code"], ["3", "3", "4"], ["2", "3", "6"], ["·", "·", "·"]]
    focus: [[4, 0], [4, 1], [4, 2]]
  - title: "恢复请求次序"
    detail: "即使执行器按适配器分组计算，也要把结果对应回原来的请求行。"
    cells: [["A", "B", "C"], ["1 与 2", "2 与 1", "3 与 1"], ["code", "chat", "code"], ["3", "3", "4"], ["2", "3", "6"], ["5", "6", "10"]]
    focus: [[5, 0], [5, 1], [5, 2]]
{{< /stateboard >}}

```python
import torch

x = torch.tensor([[1., 2.], [2., 1.], [3., 1.]])
base = torch.ones(2, 1)
adapters = {
    "code": (torch.tensor([[1.], [0.]]), torch.tensor([[2.]])),
    "chat": (torch.tensor([[0.], [1.]]), torch.tensor([[3.]])),
}
y = x @ base
for name, rows in [("code", [0, 2]), ("chat", [1])]:
    u, v = adapters[name]
    y[rows] += (x[rows] @ u) @ v
assert y.flatten().tolist() == [5, 6, 10]
```

## 加载成功以后，三条请求一定能进同一批吗

`--lora-paths` 指定预先加载的适配器及名称。`--max-loaded-loras` 限制 CPU 内存中加载的数量。`--max-loras-per-batch` 约束一个运行批次里允许使用的不同适配器，纯基座请求也占一个种类。三个开关回答不同的问题。

| 批次上限 | 这些请求能否放在一起 |
|---|---|
| 1 | A 与 C 可以共享 code。B 需等另一批或另一轮 |
| 2 | 适配器数量允许 A、B、C 同批，但仍要核对请求行与 KV |
| 2，另有纯基座请求 | code、chat、纯基座共三类，不能全放入同一批 |

在已准备两个匹配同一基座的本地适配器目录时，可以按以下示例启动。替换 BASE_MODEL 和两个目录变量，并确保所选后端支持目标模块和秩。

```bash
sglang serve --model-path "${BASE_MODEL:?请指定基座模型}" \
  --enable-lora --max-loras-per-batch 2 \
  --lora-paths "code=${CODE_LORA:?请指定代码适配器}" "chat=${CHAT_LORA:?请指定对话适配器}"
```

原生接口按输入次序提供 `lora_path`。聊天兼容入口则使用 `基座模型名:适配器名`。不要把两种请求体的字段混用。

```bash
curl -fsS http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":["Write a sum function","Say hello","Write a sort function"],"lora_path":["code","chat","code"],"sampling_params":{"temperature":0,"max_new_tokens":32}}'
```

分别单独请求 code、chat，再按示例混排。对照每条输入与适配器的对应关系、首轮加载时间、稳定批次吞吐与显存。相同文档在不同适配器下的 KV 也可能不同，需查看[前缀匹配的额外键](/sglang/03-memory-cache/10-radix-attention/)。

[0.5.23 LoRA 加载与路由](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/lora.mdx) · [运行参数](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/server_arguments.mdx)
