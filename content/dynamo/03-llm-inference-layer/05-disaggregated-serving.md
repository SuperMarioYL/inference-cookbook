---
title: "P/D 分离如何交接 KV"
weight: 5
description: "比较 P 完成、D 取得交接描述、KV 可读和第一次解码，区分传输等待与排队。"
---

在分离服务里，prefill worker 用提示词建立 KV 状态，decode worker 使用相同上下文继续生成。两者可以位于不同 GPU。显存地址只在各自的进程和设备上有意义，需后端协议把远端状态与本地槽位对应起来。

以 Dynamo 1.6.2 的 vLLM 双 GPU 启动脚本为例，P 配置 `NixlConnector` 与 `kv_producer`，D 配置 `kv_consumer`。P 处理请求后返回含块与远端连接信息的交接元数据，D 根据这些信息协调数据传输。前端传递的是描述本次交接的信息，大块 KV 经连接器传输。D 使用已就绪的 KV 继续解码。两端模型和传输配置必须相容。

SGLang 的实现会提供 bootstrap 地址和 room 等信息，允许后台 prefill 与传输协调有不同的时序。阅读跨后端流程图时，应先注明后端，再判断哪一步等待什么。评估分离部署可同时记录 P 排队和计算、KV 交接等待、D 排队和输出间隔。总时延的变化未必来自 GPU 算力。

## 两个池各自可以推进哪些工作

下图假设 vLLM 路径下 P 计算 A 用 6 ms，D 在第 6 ms 取得描述，到第 8 ms 才能消费 KV。为了突出交接，假设 D 一次只处理一个请求，所有时间均为示意。

{{< timeline >}}
title: "P 计算 B 时，D 可以生成 A"
unit: "毫秒"
ticks: [0, 6, 8, 12, 14, 16, 24]
tracks:
  - name: "P"
    bars: [[0, 6, "A"], [6, 12, "B"]]
  - name: "KV"
    bars: [[6, 8, "A"], [12, 14, "B"]]
  - name: "D"
    bars: [[8, 16, "A"], [16, 24, "B"]]
steps:
  - title: "描述到达"
    detail: "A 的源区已知，D 等实际传输。资源允许时 P 开始 B。"
    at: 6
  - title: "A 可读"
    detail: "连接器确认所需块可用，D 可以生成 A 的后续 token。"
    at: 8
  - title: "B 已完成交接"
    detail: "B 的数据已经到达。D 仍在处理 A，B 多等 2 ms。"
    at: 14
  - title: "D 接入 B"
    detail: "B 的等待中，交接和排队各占 2 ms。"
    at: 16
{{< /timeline >}}

同时到达的两个长提示可能排在同一个 P 上，而多个 decode 请求可以在 D 上继续生成。两个池排队时间不同。即使总 GPU 数不变，P 处理得更快也可能迫使 D 积压。扩容时先看哪个阶段超出目标。

## 检查一次传输的双方配置

| 项目 | P 侧检查 | D 侧检查 |
|---|---|---|
| 进程与设备 | `--disaggregation-mode prefill` 对应的模型与设备 | `--disaggregation-mode decode` 对应的模型与设备 |
| 连接器 | 该示例的 `NixlConnector` 和 producer 角色 | consumer 角色、可达的远端连接信息 |
| 请求关联 | prefill 完成、传出元信息与请求标识 | 取到元信息，KV 可用后开始解码 |

将[两个设备的块号](/dynamo/05-distributed-communication/05-nixl-data-transfer/)与这条时间线对照。处于解码状态却一直没有后续 token 时，可从 D 的等待点回查交接信息，区分元数据未到、传输未完成和模型前向慢。

要看一批 KV 在 P 和 D 之间实际去了哪里，可对照 [Mooncake 的直传与 Store 读写](/mooncake/02-architecture/02-request-lifecycle/)。两张图分别回答请求由谁执行、数据由谁交付。

[各后端交接契约](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/disaggregated-serving.md) · [vLLM 双 GPU 实例](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/examples/backends/vllm/launch/disagg.sh)
