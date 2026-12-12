---
title: "GSA On-Device 实现"
description: "用四位汉明距离解释设备侧检索怎样选择实际 KV，并追踪哈希、块表和有效长度。"
weight: 5
---

当前查询在设备上，注意力读取的历史 KV 也在设备上。若中间把查询发到主机选出候选，再把索引发回设备，就会多一次往返。GSAOnDevice 把候选选择放在设备侧。它省去的是这段往返，实际参与注意力的键和值仍然要读。

## 先沿着一个查询走两条路

```mermaid
flowchart TB
    Q["设备上的查询"] -->|"送到主机"| H["主机检索"]
    H -->|"返回索引"| I["设备上的候选表"]
    Q -->|"留在设备"| G["设备编码和选择"]
    G --> I
    I -->|"按索引取数"| K["原始 K、V"]
    K --> A["计算注意力"]
```

图中两个分支表示两种放置方式。要判断设备侧是否更快，还要测算哈希编码与筛选消耗的设备时间、缓存哈希的空间，以及实际读入的 KV 字节。

## 用四个位算出候选

查询和候选先映射到较短的二进制表示。汉明距离等于两串等长编码中不同位的个数。这里只用四个位说明距离的计算，省略模型实际的编码维度和窗口策略。

{{< stateboard >}}
title: "从二进制摘要回到候选编号"
rows: ["对象", "编码", "与查询异或", "距离"]
steps:
  - title: "依次编码"
    detail: "真实实现会对查询、键做编码。这里直接给定编码，原始键和值仍保留。"
    cells: [["查询", "A", "B"], ["1010", "1011", "0101"], ["·", "·", "·"], ["·", "·", "·"]]
    focus: [[1, 0]]
  - title: "比较不同位"
    detail: "异或结果中，1 表示这一位不同。"
    cells: [["查询", "A", "B"], ["1010", "1011", "0101"], ["·", "0001", "1111"], ["·", "·", "·"]]
    focus: [[2, 1], [2, 2]]
  - title: "取距离较小的候选"
    detail: "预算只够一项时选择 A。接下来访问 A 对应的实际 K、V，不把 1011 交给注意力做数值乘法。"
    cells: [["查询", "A", "B"], ["1010", "1011", "0101"], ["·", "0001", "1111"], ["·", "1", "4"]]
    focus: [[3, 1]]
{{< /stateboard >}}

```python
query = 0b1010
codes = {"A": 0b1011, "B": 0b0101}
distances = {name: (query ^ code).bit_count() for name, code in codes.items()}
assert distances == {"A": 1, "B": 4}
```

距离接近只是近似检索信号。若两个候选编码相同，原始向量仍可能不同。不要把二进制距离直接当作注意力概率。

## 从编码追到本层注意力

1. 从 [HashEncoder.compute_hash](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/gsa_on_device/hash_encoder.py#L450-L508) 确认输入形状、投影和编码的存储类型。追键的缓存时，再查同文件的 `compute_hash_and_cache`。
2. 在 [GSAOnDevice 初始化](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/gsa_on_device/gsa_on_device.py#L150-L214) 核对长度阈值与 block size。这里按 token 设定的 top-k 要符合块长约束。不能把例子里的“选一项”直接写成配置值 1。
3. 沿所用模型的选择分支比较初始块表、选中块表及有效序列长度。分别记录在哪一层启用稀疏和哪些请求仍走完整路径。

## 真实配置与性能对照

固定版离线示例选择 `ucm_sparse_config: {"GSAOnDevice": {}}`，模型配置由 `GSAOnDeviceConfig` 处理。模型家族和设备路径会影响长度阈值、哈希表示及索引布局。应先按该 tag 的支持表选择模型/引擎，再按相应模型的配置字段调整。[离线示例](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/examples/offline_inference_gsaondevice.py) · [配置类](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/sparse/gsa_on_device/gsa_on_device_config.py)

跟踪 `HashEncoder.compute_hash` 得到 query/key 的表示，再看候选选择如何更新本层 attention 的元数据。把检索搬到设备可以省去部分主机交互，也会占用设备计算和内存带宽；吞吐变化应在同一输入长度、并发、模型精度下测量。分别报告完整注意力与 GSAOnDevice 的答案正确率、P50/P99 单步耗时、额外显存和有效选择的块数。[编码实现](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/sparse/gsa_on_device/hash_encoder.py)
