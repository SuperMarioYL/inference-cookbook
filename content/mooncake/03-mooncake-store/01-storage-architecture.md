---
title: "存储架构设计"
weight: 1
description: "从 8 MiB 对象的双副本放置开始，跟踪 Master、写者和读者各自持有的状态。"
---

写入一个 8 MiB 的对象 K，要求在两个不同的内存段上各保存一份。Master 负责为 K 选择位置，客户端负责把字节写到这些位置。先看一笔成功的分配，再核对什么时候能够读到 K。

## 从三个候选里选择两个

假设 A、B、C 是三个已挂载的 segment。只有 B 和 C 各自存在足够大的可分配区间。忽略配额、介质差异和对齐开销，本次采用 B、C 的顺序，仅为演示。

{{< stateboard >}}
title: "请求两份副本时怎样遍历候选"
rows: ["候选", "余量 MiB", "结果"]
steps:
  - title: "先看首选段"
    detail: "假设本次对象需 8 MiB，A 只剩 4 MiB，B、C 空间足够。"
    cells:
      - ["A", "B", "C"]
      - ["4", "16", "12"]
      - ["·", "·", "·"]
    focus: [[0, 0], [1, 0]]
  - title: "选择两处"
    detail: "策略从剩余合格候选取得两个不同位置，先为 B 分配。"
    cells:
      - ["A", "B", "C"]
      - ["4", "8", "12"]
      - ["跳过", "副本1", "·"]
    focus: [[1, 1], [2, 1]]
  - title: "达到副本数"
    detail: "C 也成功分配，返回两份描述符。图中剩余容量的单位是 MiB。"
    cells:
      - ["A", "B", "C"]
      - ["4", "8", "4"]
      - ["跳过", "副本1", "副本2"]
    focus: [[1, 2], [2, 2]]
{{< /stateboard >}}

池子一共减少 16 MiB，对象有效内容仍是 8 MiB。若 B 剩余的 16 MiB 被切成多个不相邻的小空洞，结果还可能不同。可在[分配器示例](/mooncake/03-mooncake-store/04-memory-allocators/)对比可用总量与最大连续范围。

## Master 负责记录，谁搬字节

{{< trace >}}
title: "K 从分配到读回"
actors: ["写者", "Master", "持有者", "读者"]
steps:
  - from: 0
    to: 1
    label: "PutStart"
    detail: "按租户和对象键开始写，提出本次副本需求。"
  - from: 1
    to: 0
    label: "返回 B、C"
    detail: "Master 记录处理中副本，回复各位置描述。"
  - from: 0
    to: 2
    label: "填充两份数据"
    detail: "这里将 B、C 的持有者合为一列。实际字节沿客户端的数据通路写入。"
  - from: 2
    to: 0
    label: "确认各自结果"
    detail: "写者检查本次需要完成的写入。"
  - from: 0
    to: 1
    label: "PutEnd"
    detail: "Master 核验写者并推进目标副本状态。"
  - from: 3
    to: 1
    label: "查询 K"
    detail: "读取方取得当前可用的位置。"
  - from: 1
    to: 3
    label: "返回可读描述"
    detail: "读取方选择一份有效副本，不需要把两份都读回来。"
  - from: 2
    to: 3
    label: "读回 8 MiB"
    detail: "持有者提供字节。若一份副本已经离场，需要核实其他副本仍然有效。"
{{< /trace >}}

## 同一个 key 在不同阶段能查到什么

| K 的状态 | 普通读者的观察 |
|---|---|
| 从未写入或记录已删除 | 可能得到 `OBJECT_NOT_FOUND` |
| 已分配，尚无可读副本 | 可能得到 `REPLICA_IS_NOT_READY` |
| 至少一份完成且句柄有效 | 返回可读位置及相应租约 |
| B 已失效，C 有效 | 可以改读 C，实际是否能读回还依赖数据通路 |

对照 [v0.3.14 的元数据设计](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/store/metadata-management.md)。对象记录里保留租户、写者、大小和副本向量。访问器保护特定键的状态，内存句柄依赖所在 segment 仍有效。下一步沿 [PutEnd 和撤销](/mooncake/03-mooncake-store/02-master-service/)找出中途失败时由谁释放未完成的副本。
