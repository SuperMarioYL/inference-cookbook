---
title: "ModelRunner"
weight: 5
description: "按两条解码请求核对输入 ID、位置、请求行、写槽和输出归属，再追查普通执行与图重放。"
---

调度器决定 A、B 本轮各算一个位置。ModelRunner 收到的工作已经组织为张量，要正确执行，它仍要知道每个 token 属于哪条请求、处于哪个位置、写入哪个槽。把这几个编号混在一起，即使张量形状正确，访问的也可能是另一份历史。

## 从两条请求组装一次设备输入

假定是普通单设备解码，每个请求恰有一个待执行位置，没有填充。A 已处理四个位置，输入 45 将成为位置 4。B 已处理三个，输入 78 将成为位置 3。这里所有数字都是教学值。

{{< stateboard >}}
title: "从两条请求组装一次设备输入"
rows: ["批内请求", "输入 ID", "逻辑位置", "请求行", "写入槽"]
steps:
  - title: "先排出本轮输入"
    detail: "每列表示一个请求在本轮数组中的位置。输入 ID 是词表索引。"
    cells: [["A", "B"], ["45", "78"], ["·", "·"], ["·", "·"], ["·", "·"]]
    focus: [[1, 0], [1, 1]]
  - title: "确定历史"
    detail: "A 和 B 查请求池的第 3 和第 7 行。逻辑位置由各自的历史决定。"
    cells: [["A", "B"], ["45", "78"], ["4", "3"], ["3", "7"], ["·", "·"]]
    focus: [[2, 0], [2, 1], [3, 0], [3, 1]]
  - title: "写入本轮键值"
    detail: "两个新位置分别写入槽 22、31。采样结果还要按 A、B 的批内次序交回。"
    cells: [["A", "B"], ["45", "78"], ["4", "3"], ["3", "7"], ["22", "31"]]
    focus: [[4, 0], [4, 1]]
{{< /stateboard >}}

对照 [ForwardBatch 的核心字段](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/forward_batch_info.py#L493-L520)，可以在断点处依次读取这些值。

| 字段 | 本例 | 用途 |
|---|---|---|
| batch_size | 2 | 本轮请求数 |
| input_ids | [45,78] | 待送入模型的位置内容 |
| req_pool_indices | [3,7] | 到请求池查历史的行号 |
| seq_lens | [5,4] | 含本轮输入的长度 |
| out_cache_loc | [22,31] | 这次要写入的 KV 位置 |

在[这个版本的构造入口](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/forward_batch_info.py#L958-L981)，`ForwardBatch.init_new` 接收 ScheduleBatch 和 ModelRunner，并借用批次中的一些张量。创建一个新的 Python 对象并不表示底层张量已经各复制一份。排查重叠执行时还应关注缓冲何时被下一批复用。

## 启动时分配什么，运行时改什么

| 阶段 | 需要保存的状态 | 下一次请求到来时 |
|---|---|---|
| 加载模型 | 本 rank 的权重、精度与加载器配置 | 重用已加载参数 |
| 准备存储和后端 | 请求池、KV 池、注意力后端 | 更新有效行和写入位置 |
| 可选图捕获 | 支持形状、图实例、长期缓冲 | 复制当前批数据，检查能否重放 |
| 执行模型 | 本轮位置、注意力元数据、输出 | 按批次交给采样或后续阶段 |

查看[加载入口](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/model_runner.py#L1270)时记录权重是否已经就绪。再看[图初始化](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/model_runner.py#L1170)。若问题每批都出现，优先检查请求映射和执行入口，启动时只发生一次的权重读取可以先放到一边。

## 图重放和普通执行在哪里分开

[ModelRunner._forward_raw](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/model_runner.py#L1963-L2011)先看当前模式和解码图执行器能否接受这批输入。如果可以，就由对应执行器写入所需输入并执行。否则继续准备当前批次，再判断分段预填充、预填充图或普通执行。

{{< trace >}}
title: "已有图怎样执行一组新输入"
actors: ["批次", "缓冲区", "执行侧"]
steps:
  - from: 0
    to: 1
    label: "写入 45 和 78"
    detail: "选择已经捕获的形状，更新输入 ID、位置与缓存索引。示例正好匹配两行。"
  - from: 1
    to: 2
    label: "提交同一份图"
    detail: "图重用已捕获的操作与缓冲地址，计算的数据来自这批输入。"
  - from: 2
    to: 1
    label: "得到新结果"
    detail: "结果回到图使用的输出缓冲。后续读取要在缓冲再次覆盖前完成。"
  - from: 1
    to: 0
    label: "取有效行"
    detail: "把输出对应回 A、B。若有补齐行，不能把补齐项返回给客户端。"
{{< /trace >}}

[后半段分派](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/model_runner.py#L2029-L2073)返回的 ModelRunnerOutput 包含 `logits_output` 和 `can_run_graph`。看到解码图未命中，还不能断言预填充图也未执行。结合[前向模式](/sglang/04-batching-scheduling/16-forward-modes/)和[图捕获条件](/sglang/05-performance/17-cuda-graph/)再判定实际路径。

## 验证映射

保持请求行号和写槽不变，把批次次序交换为 B、A。输入变成 [78,45]，请求行变成 [7,3]，写槽变成 [31,22]。如果只有 ID 数组交换了，先查组批和重排。若所有数组都一致，再沿[缓存池的两级寻址](/sglang/03-memory-cache/11-memory-pool/)查物理位置。
