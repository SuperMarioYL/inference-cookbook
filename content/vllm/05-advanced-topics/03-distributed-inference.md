---
title: "分布式推理"
weight: 3
description: "从两卡矩阵乘法的拼接与求和开始，跟踪四卡 TP=2、PP=2 的权重、通信和流水线空位。"
---

把一层拆给两张卡，有时只需把两边的结果并排放好，有时却必须把它们逐项相加。区别在于切的是输出维度还是输入维度。先算一个两列的小矩阵，再把这一步放进四张卡的部署。

## 列切分和行切分

用行向量约定 `Y=XW`。X 为 [2,3]，W 的两行分别是 [4,1]、[5,2]。单卡结果是 [23,8]。

{{< stateboard >}}
title: "同一个矩阵，两种分工"
rows: ["对象", "卡 0", "卡 1"]
steps:
  - title: "按输出列分"
    detail: "两卡都拿完整输入。卡 0 有第一列，卡 1 有第二列。"
    cells: [["输入", "权重"], ["2 和 3", "4 和 5"], ["2 和 3", "1 和 2"]]
    focus: [[0, 1], [1, 1], [2, 1]]
  - title: "列分片的结果"
    detail: "第一列是 2×4＋3×5，第二列是 2×1＋3×2。两列并排就是完整输出。"
    cells: [["结果", "列号"], ["23", "第 0 列"], ["8", "第 1 列"]]
    focus: [[1, 0], [2, 0]]
  - title: "按输入维分"
    detail: "换一种做法。两卡各取一个输入维度与权重的对应行，各自算出两列的部分和。"
    cells: [["第 0 列", "第 1 列"], ["8", "2"], ["15", "6"]]
    focus: [[1, 0], [1, 1], [2, 0], [2, 1]]
  - title: "归约以后"
    detail: "两个局部向量逐项相加，AllReduce 将完整和送到两卡。"
    cells: [["第 0 列", "第 1 列"], ["23", "8"], ["23", "8"]]
    focus: [[1, 0], [1, 1], [2, 0], [2, 1]]
{{< /stateboard >}}

```python
import torch

x = torch.tensor([[2, 3]])
w = torch.tensor([[4, 1], [5, 2]])
columns = [x @ column for column in w.chunk(2, dim=1)]
parts = [a @ b for a, b in zip(x.chunk(2, dim=1), w.chunk(2, dim=0))]
assert torch.cat(columns, dim=1).tolist() == [[23, 8]]
assert torch.equal(parts[0] + parts[1], x @ w)
```

**张量并行（TP）**把同一层的参数分给多个 rank。rank 是一个参与计算的进程在相应组里的编号。列切之后，若下一层直接接收输入分片，就可以省去一次收集。确实需要完整结果时才做 AllGather。[列并行的 gather_output](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/linear.py#L616-L633)控制这一步。[行并行](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/linear.py#L1799-L1827)则将相同输出位置上的部分和归约。

| 每个 rank 原有一个值 | 求和 AllReduce 后各自得到 | AllGather 后各自得到 |
|---|---|---|
| rank 0、1、2、3 各持 1、2、3、4 | 10 | [1,2,3,4] |

## 四张卡如何分成两段

**流水线并行（PP）**让不同的卡负责连续的模型层。下面把一个 32 层教学模型分成两段，每段内部再做两路 TP。实际模型还需分配嵌入、末端归一化和输出头。

| 流水段 | 负责层 | 组内参与者 | 交给下一步的内容 |
|---|---|---|---|
| 0 | 0–15 | GPU 0、1 | 这一段的中间激活及所需残差 |
| 1 | 16–31 | GPU 2、3 | 最终隐藏状态，接输出处理 |

同段在层内做集合通信，跨段沿对应的流水组传递激活。例如按本例的连续编号，可让 0 与 2 一组、1 与 3 一组。实际运行先核对[并行组的建立方式](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/distributed/parallel_state.py)和各进程日志。

{{< mechanism "vllm-pipeline-slots" >}}

A、B、C 表示三个可独立推进的微批。忽略传输，假定每段耗时一个时隙，则三批通过两段要四个时隙。两条轨道共有八个格子，其中六个计算，两个空闲。增加微批可以分摊填充和排空成本，单条请求仍需依次经过两段。若第二段更慢，第一段提交后还可能等待。

## 按部署目标选并行方式

| 目标 | 候选做法 | 先检查 |
|---|---|---|
| 单卡容不下权重和 KV | TP 或 PP | 每卡实际分片量、临时空间和 KV 头是否复制 |
| 已经放得下，希望提高并发 | 数据并行 DP，复制完整服务单元 | 每副本的请求队列和本地缓存命中 |
| 想隔离长提示对解码的影响 | 将预填充和解码分到独立实例 | 跨实例 KV 搬运耗时、目标端空间与就绪事件 |

例如 70B 权重若每参数 2 字节，裸权重约 140 GB。若另假定 80 层、8 个 KV 头、头维度 128、KV 为 FP16，32 条互不共享的 4096 位置请求需要 40 GiB KV。先统一单位，再按各卡实际层数和头数分配。工作区、激活和集合通信缓冲也占用空间。

### 启动一个四卡实例

以下命令展示 TP×PP 配置。需有对应模型的访问权限、兼容的设备和足够容量。启动前先在服务环境检查可见设备与互联。

```bash
nvidia-smi -L
nvidia-smi topo -m
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 2 --pipeline-parallel-size 2
```

记录四个 worker 的 rank、设备与组号，再按[在线服务入口](/vllm/04-code-walkthrough/01-entry-points/)发送请求，使用当前服务公布的模型名。如果初始化卡住，先找最早没有进入组的进程。若请求阶段卡住，再对齐相邻段的批号、发送接收和同段归约。多节点的进程派发还取决于[执行器](/vllm/04-code-walkthrough/02-executor-worker/)。

## 预填充和解码分离时传什么

PP 传的是同一次前向的中间结果。预填充与解码分离时，解码实例要能接着读取历史 KV。以下演示目标端先准备接收位置的一种顺序，具体事件以所用连接器为准。

{{< trace >}}
title: "一次跨实例交接"
actors: ["协调方", "预填充端", "解码端"]
steps:
  - from: 0
    to: 1
    label: "提交提示"
    detail: "预填充端执行输入并暂时持有源块。"
  - from: 0
    to: 2
    label: "准备后续请求"
    detail: "解码端按本地容量准备目标位置，源端和目标端的块号可以不同。"
  - from: 1
    to: 2
    label: "数据传送"
    detail: "两端按连接器约定将所需 KV 对应到目标位置。"
  - from: 2
    to: 2
    label: "确认可读"
    detail: "控制消息已到达不代表设备数据已经就绪。解码要等待所需内容可用。"
  - from: 1
    to: 0
    label: "结束源块占用"
    detail: "传输对源数据的引用释放后，源端才能安全复用相应空间。"
{{< /trace >}}

可对照 [Mooncake 的源块与目标块](/mooncake/12-code-walkthrough/02-decode-request-trace/) 看一条具体传输链路。

## 参考资料

1. [Megatron-LM 论文](https://arxiv.org/abs/1909.08053)
2. [GPipe 论文](https://arxiv.org/abs/1811.06965)
3. [NCCL 官方文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)
4. [vLLM 0.33.0 并行与扩展指南](https://docs.vllm.ai/en/v0.33.0/serving/parallelism_scaling/)
5. [Ray 官方文档](https://docs.ray.io/)
