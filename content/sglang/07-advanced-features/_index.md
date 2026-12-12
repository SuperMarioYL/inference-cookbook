---
title: "高级特性篇"
linkTitle: "高级特性篇"
weight: 7
description: "对照普通文本请求，识别结构化输出、LoRA 与图像输入各自改变的步骤。"
---

| 请求中增加了什么 | 影响的位置 | 阅读入口 |
|---|---|---|
| 语法 | 每次采样允许选择的 ID | [只生成 true 或 false](/sglang/07-advanced-features/24-structured-output/) |
| 适配器 | 线性层中各行的低秩增量 | [三条请求共享基座](/sglang/07-advanced-features/25-lora-support/) |
| 图片 | 语言模型需要读取的输入位置 | [三通道图片怎样展开](/sglang/07-advanced-features/26-multimodal/) |

如果对普通文本的输入与采样还不熟悉，可先跟踪[一次完整生成](/sglang/02-core-architecture/04-request-lifecycle/)。
