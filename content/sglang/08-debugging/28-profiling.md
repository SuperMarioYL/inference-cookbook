---
title: "性能分析"
weight: 2
description: "读懂一批请求在 CPU、GPU 与通信之间的 9 毫秒，复现 SGLang 基线和采样窗口。"
---

“首个输出慢”可能发生在排队、输入准备、设备执行或响应发送。先找出时间花在哪一段，再用能看见这一段的工具采样。客户端统计描述用户体验，设备轨迹解释设备在做什么。

## 一条时间线怎样读

下图是一批请求的教学时间，不是某张卡的实测。以调度器开始准备这批输入为 0，CPU 在 2 ms 提交，5–7 ms 做一次通信，9 ms 收到结果。图中没有更早的排队时间和更晚的 HTTP 回传。

{{< timeline >}}
title: "沿同一批标记一次时间线"
unit: "毫秒"
ticks: [0, 2, 5, 7, 9]
tracks:
  - name: "CPU"
    bars: [[0, 2, "准备"]]
  - name: "GPU"
    bars: [[2, 5, "计算"], [7, 9, "计算"]]
  - name: "通信"
    bars: [[5, 7, "归约"]]
steps:
  - at: 2
    title: "开始执行"
    detail: "准备占 2 ms，设备从这里开始计算。CPU 接下来可处理其他已经就绪的工作。"
  - at: 5
    title: "第一个计算区间结束"
    detail: "从 2 到 5 共 3 ms。下一个算子在本例必须等到归约完成。"
  - at: 7
    title: "归约返回"
    detail: "通信独占 2 ms，没有被其他计算覆盖。"
  - at: 9
    title: "收取结果"
    detail: "后续计算用了 2 ms。这批从准备到完成共 9 ms，设备计算合计 5 ms。"
{{< /timeline >}}

若在 5–7 ms 期间发现另一批也在设备上执行，应按轨道比较重叠部分。对所有事件的 duration 求和会重复计算同一段墙钟时间。下面的标准库示例演示怎样核对区间。

```python
def occupied_ms(intervals):
    total = 0
    right = 0
    for start, end in sorted(intervals):
        assert 0 <= start <= end
        total += max(0, end - max(right, start))
        right = max(right, end)
    return total

compute = [(2, 5), (7, 9)]
communication = [(5, 7)]
assert occupied_ms(compute) == 5
assert occupied_ms(compute + communication) == 7
assert occupied_ms(compute + communication + [(4, 6)]) == 7
```

## 先跑无采样基线，再录一小段

以下使用 SGLang 0.5.23 自带的在线压测客户端。假设已按[快速开始](/sglang/01-getting-started/02-quick-start/)在本机 30000 端口启动 CUDA 文本服务，客户端可以访问同一模型的 tokenizer。这里生成随机提示，目标是观察一组受控请求，无法代替真实业务的长度及共享前缀分布。

```bash
python -m sglang.bench_serving --backend sglang \
  --model Qwen/Qwen3-0.6B --dataset-name random \
  --random-input-len 256 --random-output-len 32 \
  --max-concurrency 16 --num-prompts 80
```

先让服务完成初始化和预热，再保留无采样的结果。使用相同参数另跑一个采样窗口。以下目录由服务端写入，应能被服务进程访问。

```bash
python -m sglang.bench_serving --backend sglang \
  --model Qwen/Qwen3-0.6B --dataset-name random \
  --random-input-len 256 --random-output-len 32 \
  --max-concurrency 16 --num-prompts 80 \
  --profile --profile-output-dir /tmp/sglang-profile
```

用轨迹查看器打开服务端产生的 trace，定位同一时间窗口、批次和 rank。带采样运行有额外开销，性能比较仍取无采样结果。需要逐条重放时，保留固定请求集和到达时间。预填充和解码分离部署时分别采集两侧，具体开关参见[官方测量入口](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/developer_guide/benchmark_and_profiling.mdx)。

## 工具和证据怎样配对

| 要回答的问题 | 观察对象和工具 | 需要保留的证据 |
|---|---|---|
| CPU 在做分词还是等待 | 对应进程的 py-spy 栈采样 | 进程、采样时段、调用路径 |
| 哪个算子占据设备时间 | worker 的 torch.profiler | CUDA 事件总时长、调用次数和输入形状 |
| 设备空档前是谁没有提交 | Nsight Systems 的 CPU、CUDA 与通信轨 | 同一批的提交与依赖事件 |
| 内存增长来自哪里 | Python 用 tracemalloc，GPU 看分配器与设备占用 | 分配前后变化、峰值和常驻量 |

火焰图与时间线的横轴含义不同。假设 100 个栈样本中，60 个经过 A，40 个经过 B，A 的两个子调用各出现 30 次。火焰图中 A 宽 60%，它的两个子块各占整图的 30%。子调用的样本已经计入父项，不能再加一次。宽度不表示这些调用连续运行了多久。

## 如何验证一次优化

假如归约占 2 ms，先确认这 2 ms 是否真的阻塞后续计算。观察其他 rank 何时进入同一 collective，区分链路传输和某个参与者晚到。若怀疑显存带宽，检查实际读写字节及带宽，再比较改变批量后每个输出的成本。单一 GPU 利用率不能确定瓶颈。

只改变一项配置，保持预热、请求分布、并发和统计窗口一致。分别报告完成请求数、输出 token/s、首个非空文本的延迟分位数与相邻输出间隔。如果吞吐增加但尾部等待也增长，回到[逐轮选批](/sglang/02-core-architecture/06-scheduler-deep-dive/)检查长输入占用的预算。
