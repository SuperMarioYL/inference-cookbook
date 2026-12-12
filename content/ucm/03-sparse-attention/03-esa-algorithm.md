---
title: "ESA 算法详解"
description: "沿一个 ESA 检索任务把表示槽还原为块键，对照前后两轮设备映射，找出真正需要加载的数据。"
weight: 3
---

ESA 用较小的块表示检索历史，然后才读取选中的 KV。**检索返回的槽号、请求里的块序号、实际要填充的设备块号是三套编号。** 看懂它们之间的对应，比先看检索线程更有用。

## 四个候选，两次实际映射

以下是教学数据，假设 A 至 D 是可检索的中间区域，首尾另有保留窗口。A、B、C、D 的表示分别在槽 9、4、7、2。检索取两项，目标是设备块 19 和 8。

{{< stateboard >}}
title: "从摘要槽找回 B、D 的原始 KV"
rows: ["文档块", "表示槽", "示例分数", "设备目标"]
steps:
  - title: "提交检索"
    detail: "比较当前查询和这些表示。表示槽的编号无需与文档顺序相同。"
    cells: [["A", "B", "C", "D"], ["9", "4", "7", "2"], ["·", "·", "·", "·"], ["·", "·", "·", "·"]]
    focus: [[1, 1], [1, 3]]
  - title: "取回槽 4、2"
    detail: "按分数从高到低选 B、D。检索器返回的是表示槽号。"
    cells: [["A", "B", "C", "D"], ["9", "4", "7", "2"], ["0.2", "0.8", "0.1", "0.6"], ["·", "·", "·", "·"]]
    focus: [[2, 1], [2, 3]]
  - title: "还原块并安排加载"
    detail: "把槽 4、2 还原为 B、D 对应的键，再与目标 19、8 配对。"
    cells: [["A", "B", "C", "D"], ["9", "4", "7", "2"], ["0.2", "0.8", "0.1", "0.6"], ["·", "19", "·", "8"]]
    focus: [[3, 1], [3, 3]]
{{< /stateboard >}}

如果上一轮设备块 19 已有 B，而 8 中是 C，那么本次只需把 D 放到 8。下面的代码复算这一步，假设所有键互异，省略异步传输。

```python
by_slot = {9: "A", 4: "B", 7: "C", 2: "D"}
selected = [4, 2]
targets = dict(zip([19, 8], [by_slot[s] for s in selected]))
previous = {19: "B", 8: "C"}
loads = {dst: key for dst, key in targets.items() if previous.get(dst) != key}
assert loads == {8: "D"}
```

## 对照真正的调用顺序

{{< trace >}}
title: "同一请求在第 i 层的一次检索"
actors: ["层状态", "检索线程", "存储", "注意力"]
steps:
  - from: 0
    to: 1
    label: "提交查询与槽列表"
    detail: "先按请求在批次中的起点和长度截取 query。任务句柄由当前请求、当前层的状态持有。"
  - from: 1
    to: 0
    label: "按句柄取回结果"
    detail: "等待指定检索，得到选中槽。取回候选并不表示 KV 已到设备。"
  - from: 0
    to: 2
    label: "只加载变化项"
    detail: "沿槽到块键的映射还原候选，再比较新旧目标表。例子只需 D。"
  - from: 2
    to: 0
    label: "确认数据就绪"
    detail: "新目标满足读取条件后才能使用，尚在途时不能把检索完成当作加载完成。"
  - from: 0
    to: 3
    label: "提供本层块表"
    detail: "将检索区域与起始、局部窗口一起考虑。读完整 KV 做注意力。"
{{< /trace >}}

[v0.9.1 的 start_retrieval 和 wait_retrieval_and_start_load](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/esa/esa.py#L295-L344)先调整查询头与键头的对应关系，再用 `int(sparse_range * sparse_ratio)` 计算候选数。`slots_to_relative_indexes` 将表示槽映回相对块号，再用块号查 `block_hashes`。最后用 `diff_two_map` 找出变化的目标映射。[检索线程接口](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/esa/retrieval/retrieval_worker.py#L11-L36)将提交、轮询、等待与取结果分开。

## 选中数、访问数和搬运数

若抽象地把 B、D 与必留窗口 C、D 合并，去重后总共是 B、C、D 三块。实际实现需先看哪些位置已被排除在候选区之外。不能直接把 top-k 当成最终注意力范围，也不能用最后的块数乘块长推断实际传输量。

## 实际配置和示例

`examples/offline_inference_esa.py` 为模型建立真实的 vLLM 配置，再把 `ucm_sparse_config.ESA` 交给工厂。该示例的起始窗口 1、本地窗口 2、最少 4 块、选择比例 0.3 和检索步长 5 是该实验配置；窗口、比率和可用上下文一起决定能选多少块。准备模型、LongBench 数据集和存储目录后从固定版本仓库运行：

```bash
python examples/offline_inference_esa.py
```

分别检查 `ESA.request_begin` 的元数据、`attention_begin` 中实际选择的块与本层注意力输出。若请求还处于分块 prefill，要区别“这一调度步的长度”和“完整请求的长度”。[上游示例](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/examples/offline_inference_esa.py) · [算法实现](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/sparse/esa/esa.py)

比较长短输入时，应把表示生成、检索等待、实际加载和注意力分别计时，同时对照完整注意力的答案。只在相同模型与输入分布下讨论交叉点。
