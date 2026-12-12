---
title: "存储抽象层设计"
description: "从 A、B、C 三个块和加载句柄 T，区分 V1 的连续下标、实际数据与旧 Mooncake 适配器的完成契约。"
weight: 1
---

调度器问“开头有几个块能复用”，执行端问“何时能往模型里传”。这两个问题对应不同的接口。第一步只需要块标识，第二步还要有实际的目标地址，以及一次传输的完成结果。

## 从 V1 的一次命中开始

设一条请求包含 A、B、C 三个完整块，每块 128 个 token。A、C 已存在，B 缺失。即使 C 在存储里，普通连续前缀也只能跳过 A 的 128 个位置。

{{< stateboard >}}
title: "逐块存在与连续前缀的返回值"
rows: ["输入块", "是否存在", "前缀覆盖"]
steps:
  - title: "从左开始"
    detail: "A 已存在，连续前缀暂时覆盖第一块。"
    cells:
      - ["A", "B", "C"]
      - ["真", "·", "·"]
      - ["是", "·", "·"]
    focus: [[0, 0], [1, 0], [2, 0]]
  - title: "遇到缺口"
    detail: "B 缺失，普通前缀以 A 结束，最后连续命中下标是 0。"
    cells:
      - ["A", "B", "C"]
      - ["真", "假", "·"]
      - ["是", "否", "·"]
    focus: [[1, 1], [2, 1]]
  - title: "看后面的 C"
    detail: "逐块查询仍可返回 C 存在；普通前缀查询到 B 已经停止。"
    cells:
      - ["A", "B", "C"]
      - ["真", "假", "真"]
      - ["是", "否", "否"]
    focus: [[1, 2], [2, 2]]
{{< /stateboard >}}

| 传给 V1 的同一组块 | 本例返回值 | 调用方怎样使用 |
|---|---|---|
| `lookup` | 真、假、真 | 逐块检查存在性 |
| `lookup_on_prefix` | 0 | 最后连续下标 0，共 1 块。首块未命中时返回 −1 |
| `lookup_on_reverse` | 2 | 从右向左找到的可用位置。不能以此推断连续长度 |

加载接口 `load` 按块接收 `shard_index` 和二维目标张量列表，写出时 `dump` 接收相同形状的源描述；地址版接口用于调用方已经持有实际缓冲区地址的场景。`wait` 等待任务完成，`check` 返回布尔完成状态。V1 没有旧基类的独立 `commit` 接口；调用方应按它实际持有的后端类型使用对应契约。[V1 抽象与参数](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/ucmstore_v1.py)

## 任务句柄不能当作数据

{{< trace >}}
title: "A 已命中，设备槽 19 何时能读"
actors: ["执行端", "Store", "设备槽 19", "模型层"]
steps:
  - from: 0
    to: 1
    label: "读 A 到槽 19"
    detail: "上层传入块标识、分片与目标缓冲描述。这时目标尚不能消费。"
  - from: 1
    to: 0
    label: "返回句柄 T"
    detail: "提交完成可以处理其他工作。缓冲仍归这项任务使用。"
  - from: 1
    to: 2
    label: "复制字节"
    detail: "具体后端把 A 填入目标。读请求和实际字节沿不同方向传递。"
  - from: 0
    to: 1
    label: "等待 T"
    detail: "等待这次加载，按具体实现检查完成结果。若传输失败，本层不能使用这个槽。"
  - from: 2
    to: 3
    label: "成功后读取"
    detail: "只有满足该路径上的同步条件，模型层才能读到 A。"
{{< /trace >}}

保存方向恰好反过来。若模型还在写源块，需要先让复制等计算事件。提交 `dump` 后，执行端也不能立即改写源块。要分开看源数据何时已复制、何时可以回收以及后端何时允许其他请求读。[主机缓冲的两个队列](./04-cache-backend.md)负责其中不同阶段。

## 为什么同一个 C 会有不同的键

在 v0.9.1 的 vLLM 路径中，`RequestHasher` 先根据 caller 提供的模型、并行与布局命名空间得到链根。每个完整块把前一摘要、本块 token 和影响 KV 的额外语义一起序列化，哈希时再包含命名空间；末尾不足一块的 token 留给引擎计算。这种前缀链会把中间一块的变化传播给后续块。

{{< stateboard >}}
title: "一块发生变化，后面的哈希也跟着变"
rows: ["第一次", "第二次", "块键"]
steps:
  - title: "第一块相同"
    detail: "两次请求使用同一命名空间，第一块 token 和额外语义相同。"
    cells:
      - ["A", "B", "C"]
      - ["A", "R", "C"]
      - ["同", "·", "·"]
    focus: [[2, 0]]
  - title: "第二块改变"
    detail: "第二块输入从 B 变为 R，块键开始分叉。"
    cells:
      - ["A", "B", "C"]
      - ["A", "R", "C"]
      - ["同", "异", "·"]
    focus: [[0, 1], [1, 1], [2, 1]]
  - title: "相同 C 接在不同父键后"
    detail: "第三块虽然还是 C，父摘要已经不同，沿链计算出来的键也不同。"
    cells:
      - ["A", "B", "C"]
      - ["A", "R", "C"]
      - ["同", "异", "异"]
    focus: [[0, 2], [1, 2], [2, 2]]
{{< /stateboard >}}

在 [RequestHasher](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/integration/vllm/request_hasher.py) 中跟从 `make_request_block_hasher` 到 `__call__`，对照 [多模态与 DCP 隔离测试](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/test/test_ucm_request_hasher.py)。同一前缀与实际后端可见只是必要条件，布局或模型语义改变时应检查是否还能复用。

## 旧 Mooncake 适配器有哪些不同

先确认调用方实际选择的[工厂](./02-factory-pattern.md)。下面的旧接口与上文 V1 的任务类型、参数和结束方式不同。

| 后端例子 | 数据描述 | 收尾方式 |
|---|---|---|
| V1 的 `UcmPipelineStore` | 二进制块 ID、分片索引、张量或地址 | `check` 看是否结束，`wait` 等待任务，按具体契约处理失败 |
| 旧接口的 `UcmMooncakeStore` | block ID 加 offset 形成对象键，例如 `A_2` | 通过句柄取回 Future，调用 `wait` 确认结果 |

旧基类提供 `commit(block_ids, is_success)` 回调。观察 v0.9.1 的 `UcmMooncakeStore` 时，实际可读边界在 Mooncake 的写入路径：其 `_dump_impl` 调用 `self.store.put`，后端成功写入后管理这个 key 的可读性，随后调用 UCM 侧的 `commit` 不会再改变对象状态。[Mooncake 后端实现](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/mooncakestore/mooncake_connector.py)

{{< stateboard >}}
title: "Mooncake 后端何时能读到新写入的 A"
rows: ["UCM 调用", "Mooncake", "A_0 状态"]
steps:
  - title: "提交 dump"
    detail: "令 block ID 为 A、offset 为 0，实际对象键为 A_0。UCM 提交写入时，后端还没有完成 put。"
    cells:
      - ["dump"]
      - ["待写入"]
      - ["未发布"]
    focus: [[0, 0]]
  - title: "后端 put 成功"
    detail: "Mooncake 完成写入并发布可读的 A。其他读取者通过该后端查询对象。"
    cells:
      - ["任务完成"]
      - ["put 成功"]
      - ["可读"]
    focus: [[1, 0], [2, 0]]
  - title: "调用 commit"
    detail: "在这个 Python 适配器中，commit 的方法体是 pass，A 保持之前的可读状态。"
    cells:
      - ["commit"]
      - ["无新操作"]
      - ["可读"]
    focus: [[0, 0], [2, 0]]
{{< /stateboard >}}

旧接口的 `Task` 是空基类。v0.9.1 的 `MooncakeTask` 额外保存 `task_id`。后端在后台事件循环调度协程，把对应 Future 放在自己的任务表里；调用方把句柄交回同一 Store，`wait` 按 ID 取出 Future 并等待结果。[Task 基类](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/ucmstore.py) · [MooncakeTask 与 wait](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/mooncakestore/mooncake_connector.py)

在已创建的 `store` 和目标张量 `dst` 上，读取 `A_2` 可写成：

```python
task = store.load(["A"], [2], [dst])
if store.wait(task) != 0:
    raise RuntimeError("A_2 加载失败")
```

此适配器的 `check` 方法体为 `pass`。读取一组块时应检查 `wait` 的返回值；`wait` 会从任务表中移出对应 Future，同一个句柄只收尾一次。旧适配器的批量 `lookup` 拼接的是 `_0`，因此查 `A` 的零号分片与读取 `A_2` 是不同操作。

## 如何扩展后端

### 选定接口

1. 继承 `UcmKVStoreBase` 或 `UcmKVStoreBaseV1`
2. 实现所有抽象方法
3. 在工厂中注册

### 定义任务与键

实现旧接口的后端需要定义各个 offset 怎样映射到实际对象，并明确读取哪个对象算命中。异步后端还要决定任务句柄如何关联执行结果、等待后何时释放源缓冲，以及失败如何传回调用方。现成的 Mooncake 示例从 block ID 和每块 offset 形成键，自己保存任务 Future，再交给 `wait` 处理。[旧接口后端示例](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/mooncakestore/mooncake_connector.py)

### 旧接口注册示意

```python
from ucm.store.factory import UcmConnectorFactory

UcmConnectorFactory.register_connector(
    name="MyCustomStore",
    module_path="my_package.custom_store",
    class_name="MyCustomStore"
)
```

---
## 代码入口

[旧接口](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/ucmstore.py)和 [V1 接口](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/ucmstore_v1.py)分别拥有各自的参数契约。追踪当前示例时，从 [V1 工厂](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/factory_v1.py) 到 [Pipeline](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/pipeline/connector.py)，再到 [POSIX 后端](./03-posix-backend.md)。
