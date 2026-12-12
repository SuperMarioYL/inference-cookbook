---
title: "一次设备与主机之间的 KV 复制"
description: "跟踪同一份 KV 从设备写出到主机、再回填新设备块，标出源缓冲占用和目标可读时刻。"
weight: 1
---

以 `Cache|Posix` 回填为例，存储层先把数据读到主机缓冲，再将字节复制到 worker 已分配的设备块。在 v0.9.1，公共传输抽象位于 C++ 的 `ucm/shared/trans`。`Stream` 同时提供同步、异步和批量复制，以及事件等待与同步操作。[Stream 接口](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/shared/trans/stream.h)

## 先把两次复制的方向分开

下图跟踪一份数据的两次搬运。A 在设备 D0 上计算完成，把副本送入主机 H。B 需要同一份数据，但获得的目标是 D1。

{{< stateboard >}}
title: "从 D0 写出，再由 H 回填 D1"
rows: ["缓冲区", "设备 D0", "主机 H", "设备 D1"]
steps:
  - title: "等待源数据"
    detail: "写出流先等 A 的计算完成。这里假设 H 由 Host Cache 持有，尚无就绪的副本。"
    cells: [["写出前", "写出中", "回填中", "回填后"], ["计算中", "·", "·", "·"], ["空", "·", "·", "·"], ["·", "·", "·", "·"]]
    focus: [[1, 0]]
  - title: "设备到主机 D2H"
    detail: "D0 已可读，复制期间不能覆盖源数据。H 正在接收，其他读取者还不能用它。"
    cells: [["写出前", "写出中", "回填中", "回填后"], ["已算完", "被读取", "·", "·"], ["空", "写入中", "·", "·"], ["·", "·", "·", "·"]]
    focus: [[1, 1], [2, 1]]
  - title: "主机到设备 H2D"
    detail: "第一次复制成功，且缓存保留了 H。B 提交回填，D1 尚不可消费。D0 是否可释放还要看其他引用。"
    cells: [["写出前", "写出中", "回填中", "回填后"], ["已算完", "被读取", "读完", "·"], ["空", "写入中", "被读取", "·"], ["·", "·", "写入中", "·"]]
    focus: [[2, 2], [3, 2]]
  - title: "消费目标"
    detail: "第二次复制报告完成，计算流满足相应依赖后即可用 D1。H 由其所有者按引用和策略决定何时回收。"
    cells: [["写出前", "写出中", "回填中", "回填后"], ["已算完", "被读取", "读完", "·"], ["空", "写入中", "被读取", "读完"], ["·", "·", "写入中", "可读"]]
    focus: [[3, 3]]
{{< /stateboard >}}

若 H 已被驱逐，回填前还要等[文件把分片补入主机](../02-storage/04-cache-backend.md)。表中刻意省去了这段读取，以便分清两次复制各自的完成点。

## 提交成功与复制完成

假设一批包含两个目标块。`HostToDeviceAsync` 返回后，调用方仍需按所用执行流的契约确认完成，才能释放源缓冲或消费目标块。遇到偶发数据错误时，记录源/目标地址、长度、所属设备、执行流和等待位置；仅比较张量形状无法发现过早复用缓冲。

## 找到对应平台的实现

- [CUDA stream](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/shared/trans/cuda/cuda_stream.cc) 和 [Ascend stream](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/shared/trans/ascend/ascend_stream.cc)各自负责调用平台运行时。
- [缓冲池](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/shared/pool/buffer_pool.h)决定缓冲的分配与回收。Host cache 的容量和传输所需的临时缓冲有不同的占用周期。
- 跨进程或跨节点的 P2P 另有 [transport 管理器](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/transport/p2p/src/core/transport_manager.cpp)。从本机 H2D 数据流推导网络传输行为时，需要确认实际走的后端。

## 传输前的依赖与传输后的完成各管什么

写出 KV 时，模型先把源数据写进设备。若 D2H 使用另一条 stream，需要一个 prerequisite 使复制等待前面的设备写入；复制完成之后，Host 缓冲才可以交给另一层持久化或回收。加载时顺序相反：后端读入缓冲后提交 H2D，使用该设备块的 attention 要等待相应事件。两处等待覆盖的是不同时间窗口。

`UcmPipelineStore.load_data` 向原生后端传递先决事件句柄和每次任务的分发选项。`RankConsistencyManager` 把 task 与返回它的 Store 绑定，后续的 `wait_load` 由同一个 Store 接收。对异步故障，仅观察提交时的返回值不够；有些错误要到 wait 才能报告。[管线地址接口](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/pipeline/connector.py) · [异步记录](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/integration/vllm/rank_consistency.py)

如果只某一个 rank 挂住，在同一请求上分别记录源地址范围、各 rank 的目标、分发选项和等待者。传输字节总数可能正确，某个 rank 的私有状态仍可能没有对应的数据供应。这与单纯提高 buffer 数或切换链路是不同层面的问题。[GLM5.3 加载分析](../04-vllm-integration/05-patch-anatomy.md)
