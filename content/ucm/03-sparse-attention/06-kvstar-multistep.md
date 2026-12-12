---
title: "KVStar 怎样跨解码步检索缓存块"
description: "用 384 个提示位置和两个相邻解码步跟踪 KVStarMultiStep 的候选、换入和实际等待。"
weight: 6
---

KVStar 在一次生成过程中持续选择要载入的历史块。当前步需要哪些块、上一轮候选是否已经就绪、哪些块要留在设备上，这些状态都随请求和层而变化。本版对应的实现是 `KVStarMultiStep`，位于 [multistep.py](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/sparse/kvstar/multistep.py)。

## 以最后一个 prefill chunk 为边界

`ReqMeta.stage` 根据是否已产生输出 token 区分 prefill 与 decode。`is_last_chunk` 比较已经计算与本步调度的 token 总数是否覆盖 prompt。假设 prompt 有 384 个 token，先调度 256 个，再调度 128 个，第二次才到达这个边界。读取 `query_offload_info` 时要结合这两个条件，才能解释当前究竟在保存哪段 query。

每一层的 `ReqPerLayerState` 保存检索和换入所需状态。`retrieval_async` 提交检索，`load_retrieve_result_async` 使用相应步数和目标块安排加载。检查每个解码步时，分别记录正在使用的块、检索出的候选和真实完成换入的目标。

分两次处理完刚才的 256 和 128 个输入位置后，首个解码步还需准备起始和局部窗口。[实现](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/kvstar/multistep.py#L356-L398)会在后续调度中检查 `retrieval_stride`。假设步长为 3，下面选 t=3 和 t+1=4，省略首步特殊处理。A、B 分别代表两个工作集。

{{< stateboard >}}
title: "查询完成与数据可读是两件事"
rows: ["时刻", "本层使用", "候选 B", "目标块"]
steps:
  - title: "第 3 步"
    detail: "当前工作集 A 可用。第 3 步满足步长条件，提交面向第 4 步的检索。"
    cells: [["3", "3 与 4 之间", "4"], ["A", "·", "·"], ["检索中", "·", "·"], ["·", "·", "·"]]
    focus: [[2, 0]]
  - title: "返回候选"
    detail: "得到 B 所需的索引后，加载路径安排真实数据换入。此时不能仅凭候选返回就开始读目标块。"
    cells: [["3", "3 与 4 之间", "4"], ["A", "·", "·"], ["检索中", "已选出", "·"], ["·", "换入中", "·"]]
    focus: [[2, 1], [3, 1]]
  - title: "第 4 步"
    detail: "本例在第 4 步等待相应传输完成。若已经完成，检查即可通过，否则等待时间会进入本步延迟。"
    cells: [["3", "3 与 4 之间", "4"], ["A", "·", "B"], ["检索中", "已选出", "B"], ["·", "换入中", "可读"]]
    focus: [[1, 2], [3, 2]]
{{< /stateboard >}}

排查时对照 [load_retrieve_result_async](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/kvstar/multistep.py#L422-L496) 的目标块与检索记录，确认它们属于同一请求、同一层和同一目标步。示意中的中间列表示依赖顺序，并不保证两个调度步之间一定有足够时间完成加载。

`examples/offline_inference_kvstar.py` 给出了所用参数、模型和运行环境的入口。比较完整注意力与检索路径时，同时记录答案、每步选择的块与 I/O 等待。[上游示例](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/examples/offline_inference_kvstar.py)
