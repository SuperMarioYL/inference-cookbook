---
title: "模型前向传播"
weight: 3
description: "沿 Llama 的四个输入位置追踪残差、GQA、KV 读写、门控前馈与最后一个位置的词表分数。"
---

A 已在解码，B 有 35 个提示位置，其中 32 个已命中。这一轮只需为 A 执行一个位置，为 B 执行三个。模型处理四行输入，普通生成只需要分别为 A、B 选出一个新 token。

以下以 vLLM 0.33.0 的 Llama、全注意力、单卡文本生成说明。为让张量可读，教学模型取隐藏宽度 32、8 个查询头、2 个 KV 头、每头 4 维。这些小数字不对应真实检查点。位置和槽都从 0 开始。

## 批次的四行如何还原为两条请求

假定 A 已计算 16 个位置，块表为 [5,2]。B 的块表为 [7,4,8]，前两块来自已算好的前缀。块长 16。

| 输入行 | 请求 | 逻辑位置 | 本次写槽 | 本轮用来选下一个 token |
|---:|---|---:|---:|---|
| 0 | A | 16 | 32 | 是 |
| 1 | B | 32 | 128 | 否 |
| 2 | B | 33 | 129 | 否 |
| 3 | B | 34 | 130 | 是 |

第 3 行的查询可以读 B 的 35 个位置，但不会读 A 的历史。元数据同时描述序列边界和块表。不能将四行拼成一条普通长度为 4 的句子做因果注意力。

## 一层里有两条残差路径

[模型层循环](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/llama.py#L406)取到词嵌入后逐层调用 [LlamaDecoderLayer.forward](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/llama.py#L313-L330)。从数学上看，一层计算两个和。

$$
u=x+\operatorname{Attn}(\operatorname{RMSNorm}(x)),\qquad
y=u+\operatorname{MLP}(\operatorname{RMSNorm}(u))
$$

实现把加法和归一化结合，返回时可能仍是两份张量。对照首次进入、经过注意力、进入下一层这三个时刻，能看出第二个加法在哪里完成。

{{< stateboard >}}
title: "一层怎样把两份张量交给下一层"
rows: ["时刻", "主分支", "残差"]
steps:
  - title: "首层入口"
    detail: "第一次没有上层留下的残差。保存输入 x 供稍后相加。"
    cells: [["首层"], ["RMSNorm(x)"], ["x"]]
    focus: [[2, 0]]
  - title: "注意力之后"
    detail: "将注意力结果与 x 相加得到 u。下一次归一化的输入是 u。"
    cells: [["前馈前"], ["RMSNorm(u)"], ["u"]]
    focus: [[1, 0], [2, 0]]
  - title: "交给下一层"
    detail: "前馈输出和 u 分开返回。下一层的输入归一化或末层后的归一化完成相加。"
    cells: [["层出口"], ["前馈结果"], ["u"]]
    focus: [[1, 0], [2, 0]]
{{< /stateboard >}}

## 为什么八个查询头只写两份 KV

[注意力投影和旋转](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/llama.py#L224-L234)先由一次 QKV 投影得到三组数据。对这里四行输入，拼接结果宽度为 32＋8＋8＝48。按查询头和 KV 头各自的宽度拆分，再根据各行的真实位置旋转 Q、K。V 无需这次旋转。

| 查询头 | 共读的物理 KV 对 | 单个位置写入 |
|---|---|---|
| Q0、Q1、Q2、Q3 | K0、V0 | 两个 4 维向量 |
| Q4、Q5、Q6、Q7 | K1、V1 | 两个 4 维向量 |

每个查询头独立算权重。这里每位置只存 16 个 KV 元素，若每个查询头独享一对则为 64 个。

{{< trace >}}
title: "块表如何参与一次注意力前向"
actors: ["注意力层", "后端", "KV 缓存"]
steps:
  - from: 0
    to: 1
    label: "提交四行投影"
    detail: "Q 宽度 32，K 和 V 各宽 8，元数据保留两条请求的边界。"
  - from: 1
    to: 2
    label: "写对应槽位"
    detail: "示例写 32、128、129、130。写索引描述这四行的新内容。"
  - from: 2
    to: 1
    label: "读取 B 的历史"
    detail: "B 的末行要读 P7、P4 和 P8 的前三格，逻辑上共 35 个位置。"
  - from: 1
    to: 1
    label: "求每头输出"
    detail: "按各自可见范围，用 Q 和 K 求权重，再对 V 加权求和。"
  - from: 1
    to: 0
    label: "交给输出投影"
    detail: "八个查询头各产生四维结果，合成宽度 32 的输入交给 o_proj。"
{{< /trace >}}

两卡张量并行时，这个例子每卡得到四个查询头和一对 KV。每卡先做本卡的注意力，再由行并行的输出投影得到同形的部分和，最后归约。若 KV 头比卡少，要阅读[分头与复制条件](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/llama.py#L143-L181)。

## 前馈层为什么会有两路输入

[LlamaMLP](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/llama.py#L82-L123)将同一行分别投影成门和内容。设中间宽度 64，一次合并投影将 [4,32] 变成 [4,128]。前 64 列经过 SiLU，后 64 列保持线性，两者逐元素相乘后降回 [4,32]。

```python
import torch
from torch.nn import functional as F

x = torch.randn(4, 32)
gate_up = torch.randn(32, 128)
down = torch.randn(64, 32)
gate, up = (x @ gate_up).chunk(2, dim=-1)
y = (F.silu(gate) * up) @ down
assert y.shape == x.shape
torch.testing.assert_close(y[3], (F.silu(gate[3]) * up[3]) @ down)
```

前馈层不在四行间交换信息。真正需要访问同一请求其他位置的是注意力。

## 从隐藏状态到采样

[LlamaForCausalLM.forward 与 compute_logits](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/llama.py#L534-L552)是两个入口。普通生成只取第 0 和第 3 行的末位置表示做词表投影。打开提示词 logprobs 或投机验证可能需要额外的行。

沿[传统 GPU runner 保存的状态](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_model_runner.py#L4233-L4252)追踪时，执行调用保存 logits 并返回 None。[核心的普通 step](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py#L677-L693)再发起采样。另一套 [Model Runner V2](https://github.com/vllm-project/vllm/blob/v0.33.0/docs/design/model_runner_v2.md)有自己的批次状态，断点应跟随实际加载的模块。

[下一篇](/vllm/04-code-walkthrough/04-sampling/)只取词表里四个候选，逐项计算温度和概率过滤的影响。
