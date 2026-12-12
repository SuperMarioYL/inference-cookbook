---
title: "UCMBlendConnector 如何描述换了位置的文本块"
description: "按 token 计算文档右移量，再检查连续前缀已经覆盖首块时，剩下的索引与位移如何对齐。"
weight: 3
---

`UCMBlendConnector` 同时处理连续前缀命中与按文档 chunk 的命中。一次请求会先判断已有前缀，再构建尚未覆盖的 chunk 描述。每个 `ChunkMetaData` 记录它在新请求中的起点、缓存时的起点、对应块、每块的命中情况。[Blend connector 实现](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/integration/vllm/blend_connector.py)

## 跟踪一个位移

若手册原来起于 token 128，现在起于 token 384，`position_offset` 为 256。若手册开头的若干完整块已经被普通前缀覆盖，`update_meta_partial_pc` 会一起移动新旧起点，并裁掉相应的哈希和命中列表。这样剩下的区间不会被重复计入。

{{< stateboard >}}
title: "两段位置同时裁剪，位移保持不变"
rows: ["块", "旧起点", "新起点", "新减旧"]
steps:
  - title: "记录两个完整块"
    detail: "块长 128。M0、M1 依次放在 128、256。"
    cells: [["M0", "M1"], ["128", "256"], ["·", "·"], ["·", "·"]]
    focus: [[1, 0], [1, 1]]
  - title: "前方多了 256 个位置"
    detail: "两列分别相减。新旧起点使用同样的 token 单位。"
    cells: [["M0", "M1"], ["128", "256"], ["384", "512"], ["+256", "+256"]]
    focus: [[3, 0], [3, 1]]
  - title: "再考虑前缀已覆盖 M0 的情形"
    detail: "若前缀路径已负责第一块，移位路径只处理 M1。起点都前进了一块，剩余位移仍为 256。"
    cells: [["已覆盖", "M1"], ["·", "256"], ["·", "512"], ["·", "+256"]]
    focus: [[0, 1], [3, 1]]
{{< /stateboard >}}

最后一步是有前缀重叠时的分支。若新旧两条请求从开头就不同，仅凭手册相同不能宣布 M0 已由前缀覆盖。此时保留两块候选，继续按各自的可用性处理。

通过 `BlendStage` 可以区分构建 chunk 缓存、构建前缀缓存和执行融合的请求阶段。调试时先查 `get_num_new_matched_tokens`、`build_connector_meta`，再沿 worker 侧的块回填与计算掩码检查同一请求。这个实现服务于文本文档融合；适配版本与 CUDA 条件见[算法说明](../03-sparse-attention/07-blend-algorithm.md)。
