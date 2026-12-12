---
title: "多模态"
weight: 3
description: "把一张 336×336 的 RGB 图切成 196 行，核对三通道展平、视觉投影和文本占位。"
---

聊天请求里只有一个图像标记，模型却可能要为这张图片处理很多位置。估算上下文之前，先弄清输入的像素怎样变成一组视觉向量，哪些向量最终进入语言模型。

## 先把一张图切开

本例只验证一种固定分块方式。将图片转成 RGB，调整到 336×336，每边按 24 个像素切一段，得到 14 行、14 列，共 196 个不重叠的 patch（图像小块）。

{{< mechanism "sglang-rgb-patches" >}}

每块有 24×24＝576 个像素，每个像素有 R、G、B 三个分量。用通道优先的顺序重排，展平后每行有 3×576＝1728 个值。下面以整数代替像素强度，便于核对每个分量来自哪里。

```python
import torch

image = torch.arange(3 * 336 * 336).reshape(3, 336, 336)
p = 24
tiles = image.unfold(1, p, p).unfold(2, p, p)
assert tiles.shape == (3, 14, 14, 24, 24)
patches = tiles.permute(1, 2, 0, 3, 4).reshape(196, 1728)
assert patches.numel() == image.numel() == 338688
assert torch.equal(patches[0].reshape(3, p, p), image[:, :p, :p])
assert torch.equal(patches[1].reshape(3, p, p), image[:, :p, p:2*p])
assert patches[0, 576] == image[1, 0, 0]
```

`unfold` 在高、宽两轴各开一个窗口。`permute` 把块所在的行和列放到最前，之后才能直接按块展平。若先把整个画面拍成一条长向量再每隔 1728 个值切分，取到的像素就不再组成这个正方形。

## 从像素到语言模型输入

假设视觉编码器为每块保留一个位置，输出宽度 1024，投影层把每行映射到语言模型的宽度 4096。为便于核数，不加额外分类位置，也不合并相邻块。

| 步骤 | 数据形状 | 这一层改变了什么 |
|---|---|---|
| 图片预处理 | 3×336×336 | 颜色、归一化和尺寸 |
| 切块并展平 | 196×1728 | 排列顺序 |
| patch 嵌入与视觉编码 | 196×1024 | 每块的表示及块间上下文 |
| 视觉投影 | 196×4096 | 每行宽度，与文本嵌入一致 |

{{< stateboard >}}
title: "一张图片和一个问题如何拼成输入"
rows: ["片段", "前端", "模型位置"]
steps:
  - title: "渲染聊天模板"
    detail: "为演算方便，模板前部用 2 个位置，问题部分用 4 个位置，另有一个图像标记。"
    cells: [["前部", "图片", "问题"], ["2", "1", "4"], ["·", "·", "·"]]
    focus: [[1, 1]]
  - title: "对齐图像表示"
    detail: "本例把标记对应到 196 个视觉向量。文字位置仍按原顺序保留。"
    cells: [["前部", "图片", "问题"], ["2", "1", "4"], ["2", "196", "4"]]
    focus: [[2, 1]]
  - title: "确定问题起点"
    detail: "从 0 编号，第一个问题位置变为 198，最后一个位置为 201。语言模型本次共用 202 个位置。"
    cells: [["前部", "图片", "问题"], ["2", "1", "4"], ["0–1", "2–197", "198–201"]]
    focus: [[2, 0], [2, 1], [2, 2]]
{{< /stateboard >}}

真实模型可能合并视觉位置、保留额外标记或走独立的跨注意力路径。以所选模型的 processor 和模板结果为准。尤其要分清“变宽”和“变长”，投影宽度翻了四倍，并不意味着输入位置也翻四倍。

## 在服务端验证一张本地图片

使用已启动的视觉语言模型，先检查 `/v1/models`。下面假定本机端口 30000 上的服务公布名称为 `Qwen/Qwen2-VL-7B-Instruct`，没有启用鉴权。安装 Python 的 openai 客户端，准备一张可读的 JPEG 文件 `image.jpg`。这一段验证聊天接口，模型的切块参数不沿用上面的教学设定。

```python
from base64 import b64encode
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="EMPTY")
model = "Qwen/Qwen2-VL-7B-Instruct"
assert model in {item.id for item in client.models.list().data}
encoded = b64encode(Path("image.jpg").read_bytes()).decode("ascii")
image_url = {"url": "data:image/jpeg;base64," + encoded}
reply = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": image_url},
        {"type": "text", "text": "图中最显眼的物体是什么？"},
    ]}],
    max_tokens=64,
)
print(reply.choices[0].message.content)
print(reply.usage)
```

先固定问题，分别发送两张明显不同的图片。若得到完全相同的回答，先核对媒体是否真的进入模板、处理器返回的网格尺寸是否合理、缓存是否区分两份视觉输入。仅凭一个输出不能定位故障。

## 宽图、视频和容量

宽图填充为正方形会产生额外空白，切成多张子图则可能增加视觉位置。记录原始宽高、实际处理尺寸、切片数量和合并后的序列长度，再与首 token 延迟对照。

如果从 16 帧视频中每隔 4 帧取一张，选中 0、4、8、12。沿用每帧 196 个位置且没有时空合并的例子，四帧共 784 个位置。真实视频模型可能在时间轴上合并若干帧。先看处理器输出，再给文本与生成预留剩余上下文。

[0.5.23 视觉请求与模型示例](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/vlm_query.mdx) · [服务入口和模型名](/sglang/01-getting-started/02-quick-start/) · [显存与 KV 估算](/sglang/03-memory-cache/09-kv-cache-basics/)
