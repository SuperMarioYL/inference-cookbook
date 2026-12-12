---
title: "专家并行"
weight: 3
description: "跟踪两个 token 的路由、跨卡分发和写回，再计算本地命中和专家偏载怎样改变通信成本。"
---

在混合专家模型（MoE）中，路由器给每个输入位置挑选一个或多个专家。专家并行（EP）把不同专家放到不同的计算进程里。于是输入最初所在的卡，可能并没有它要使用的权重。

## 一次往返

GPU 0 持有 E0，GPU 1 持有 E1。假设采用 top-1，每个 token 只挑一个专家。原顺序为位置 0 的 a 和位置 1 的 b。a 在 GPU 0 却选了 E1，b 恰好反过来。

{{< mechanism "sglang-expert-exchange" >}}

分发（dispatch）按专家所属的 rank 重新排列输入。计算完成后，合并（combine）恢复原位置。结果按 a、b 的顺序是 [E1(a), E0(b)]。若按设备号直接拼接，顺序就错了。

```python
tokens = ["a", "b"]
expert_for = [1, 0]
dispatched = sorted(range(len(tokens)), key=lambda i: expert_for[i])
restored = [None] * len(tokens)
for original_index in dispatched:
    expert = expert_for[original_index]
    restored[original_index] = f"E{expert}({tokens[original_index]})"
assert dispatched == [1, 0]
assert restored == ["E1(a)", "E0(b)"]
```

## 到底多少数据经过链路

设一个输入和返回的向量都为 4096 维，每元素 2 字节。每份单向载荷是 8192 字节。忽略路由索引、通信协议、压缩与合并优化，按每份远端任务一去一回计算。

| a 的目标 | b 的目标 | 远端任务 | 往返载荷 |
|---|---|---:|---:|
| E1 | E0 | 2 | 32 KiB |
| E0 | E0 | 1 | 16 KiB |
| E0 | E1 | 0 | 0 |

第二行通信减少，但 E0 现在接收两个任务，E1 没有任务。若每个 token 被路由到多个专家，先列出每个 token 的目标列表，逐项区分本地和远端，再结合后端是否会对同一目标卡合并发送。

## 不是每个专家都一样忙

以下是同一批 360 份专家任务的计数，平均每位专家 90 份。若各专家成本相同且分别占一张卡，最忙的 E3 处理 200 份，约为平均值的 2.22 倍。通信结束得早也可能等它完成计算。

{{< stateboard >}}
title: "同样 360 份任务如何分布"
rows: ["专家", "实际接收", "均分参照"]
steps:
  - title: "先看平均"
    detail: "若只看总数，每个专家似乎都应处理 90 份。"
    cells: [["E0", "E1", "E2", "E3"], ["·", "·", "·", "·"], ["90", "90", "90", "90"]]
    focus: [[2, 0], [2, 1], [2, 2], [2, 3]]
  - title: "核对各自负载"
    detail: "E1 只有 10 份，E3 却有 200 份。实际等待取决于专家所在的 rank 和计算时间。"
    cells: [["E0", "E1", "E2", "E3"], ["100", "10", "50", "200"], ["90", "90", "90", "90"]]
    focus: [[1, 1], [1, 3]]
{{< /stateboard >}}

对于带共享专家的模型，共享支路对全部输入工作，路由支路只运行入选的专家。若某个 token 的路由权重为 0.7 和 0.3，简化示例的输出为 `共享结果 + 0.7 × E0(x) + 0.3 × E1(x)`。实际的系数归一化和缩放由模型定义。

## 与张量并行如何组合

[张量并行](/sglang/06-distributed/21-tensor-parallelism/)可把同一个专家的矩阵切开，EP 决定不同专家分别放在哪些卡上。检查部署时要一起记录 TP、EP、每卡专家分布、`--moe-a2a-backend` 和 `--moe-runner-backend`。先确认模型、精度和依赖均支持该组合，再根据[0.5.23 EP 部署说明](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/expert_parallelism.mdx)选择启动参数。

取同一批 trace 时分别测 dispatch、各 rank 专家计算和 combine。若慢点集中在一个 rank，核对接收任务分布。若各卡均衡但合并仍慢，再检查跨节点流量与通信链路。
