---
title: "GSA 算法详解"
description: "用四个历史位置解释 gather 与 scatter，再在统一时间轴对比按需加载、及时预取与延迟预取。"
weight: 4
---

**阅读范围**　[UCM v0.9.1 的工厂](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/factory.py#L48-L54)保留了普通 GSA 的注释注册行。本节用这份实现解释集合选择与预取，运行设备侧版本请看 [GSAOnDevice](./05-gsa-on-device.md)，两者的配置不能互换。

## 选中的索引是什么

假设历史按 K0、K1、K2、K3 排列，检索选中 1 和 3。先看收集（gather）这一步。这里不要求真实内核把数据物理复制成一份新张量。

{{< stateboard >}}
title: "收集 K1、K3 后原块表还保留什么"
rows: ["原位置", "候选索引", "紧凑数据"]
steps:
  - title: "原始布局"
    detail: "四个 KV 块保存在原来的逻辑顺序中。"
    cells:
      - ["K0", "K1", "K2", "K3"]
      - ["·", "·", "·", "·"]
      - ["·", "·", "·", "·"]
    focus: [[0, 0], [0, 1], [0, 2], [0, 3]]
  - title: "选出位置"
    detail: "用 1、3 举例；索引引用原块表中的两项。"
    cells:
      - ["K0", "K1", "K2", "K3"]
      - ["1", "3", "·", "·"]
      - ["·", "·", "·", "·"]
    focus: [[1, 0], [1, 1]]
  - title: "收集候选"
    detail: "下排第 0 格指向上排的 K1，第 1 格指向 K3。这里只收集候选，原块表不变。"
    cells:
      - ["K0", "K1", "K2", "K3"]
      - ["1", "3", "·", "·"]
      - ["K1", "K3", "·", "·"]
    focus: [[2, 0], [2, 1]]
{{< /stateboard >}}

如果只给注意力传入一张更短的索引表，原始 K0 至 K3 仍在原位。要描述反向分发（scatter），还必须指出更新值和写入目标。下面用列表分开演示两种操作，后半段故意改动值，便于检查写回方向。

```python
values = [10, 20, 30, 40]
indices = [1, 3]
selected = [values[i] for i in indices]
assert selected == [20, 40]
assert values == [10, 20, 30, 40]
for index, replacement in zip(indices, [21, 41]):
    values[index] = replacement
assert values == [10, 21, 30, 41]
```

## 数据早一拍还是晚一拍

设当前步 t 用 A，下一步 t+1 在时刻 4 需要 B。若等到需要时才提交一段耗时 3 格的读取，要等到时刻 7。下图把同一次读取的开始时间分别挪到 0 和 2，其他条件不变。

{{< timeline >}}
title: "提前读 B 能省掉几格等待"
unit: "时隙"
ticks: [0, 2, 3, 4, 5, 7]
tracks:
  - name: "当前步"
    bars: [[0, 4, "算 A"]]
  - name: "按需"
    bars: [[4, 7, "读 B"]]
  - name: "早提交"
    bars: [[0, 3, "读 B"]]
  - name: "晚提交"
    bars: [[2, 5, "读 B"]]
steps:
  - at: 0
    title: "当前工作集是 A"
    detail: "假设已有 B 的预测结果和独立的目标缓冲区，可以立即提交。"
  - at: 3
    title: "早提交的 B 已可读"
    detail: "A 还要一格才算完。B 的读取已经结束。"
  - at: 4
    title: "需要下一步数据"
    detail: "按需路径刚开始。早提交无需等待，晚提交还要等一格。"
  - at: 5
    title: "晚提交的数据到达"
    detail: "晚提交省了两格等待，仍留下最后一格。"
  - at: 7
    title: "按需加载结束"
    detail: "三个读取条是互斥的三次演示，不能把它们相加成一次传输量。"
{{< /timeline >}}

若下一步改用 C，预取的 B 就占用了带宽却没有缩短等待。观察预取效果，至少配对记录提交时刻、完成时刻、第一次实际消费，以及预取后没有用到的块数。

## 在保留的源码里查哪几个对象

| 要查的事 | 入口 | 要对齐的标识 |
|---|---|---|
| 请求跨步保存了什么 | `GSAReqStat` 与 `build_sparse_meta` | 请求号、本步调度范围 |
| 准备与消费数据 | [注意力前后钩子](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/gsa/gsa.py#L627-L745) | 当前层、候选表、模型实际输入 |
| 是谁在后台取数据 | [预取实现](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/sparse/gsa/prefetch/prefetch_engine.py) | 请求与预取任务、结果可用时刻 |

```bash
rg -n 'class (GSAReqStat|TopkCal|GSA)|def (attention_begin|attention_finished|build_sparse_meta)' ucm/sparse/gsa/gsa.py
rg -n 'deal_async_prefetch' ucm/sparse/gsa/prefetch/prefetch_engine.py
```

命令从 UCM v0.9.1 仓库根目录执行。表里的两步时间例只说明依赖关系。某个请求是否真的走到预取分支，还需要核对模型和平台入口。
