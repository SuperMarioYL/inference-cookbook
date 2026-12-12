---
title: "性能基准测试与调优"
weight: 1
description: "用一组固定参数复算 tebench 的带宽与平均延迟，再比较上游分离部署的 TTFT 与 P99 ITL。"
---

假设有人给出一个 25 GB/s 的数字。先问数据从哪里读到哪里、分母用的是哪段时间。Transfer Engine 测的是一组地址间的搬运，Store 测的是按键访问对象，推理服务还要测排队和模型执行。下面先让一次 TE 测试可以复算，再说明如何阅读另外两层的结果。

## 固定一组可比较的传输参数

先按[对应版本的 tebench 说明](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/performance/mooncake/tebench.md)构建工具。在目标主机启动下面的进程，保持它运行。默认输出会提示发起端需要使用的 segment 名，按实际值填写。

```bash
./tebench --seg_type=DRAM --backend=tent
```

在发起端使用同一构建，令 `TARGET_SEG` 等于目标进程输出的段名。固定一条线程、每块 65536 字节、每批 16 块、方向为读取。先确认两端可达并有足够缓冲。若要比较具体网络，还需记录运行时选中的实际后端与设备。

```bash
./tebench --target_seg_name="${TARGET_SEG:?请先填写目标端输出的段名}" \
  --seg_type=DRAM --backend=tent --op_type=read \
  --start_block_size=65536 --max_block_size=65536 \
  --start_batch_size=16 --max_batch_size=16 \
  --start_num_threads=1 --max_num_threads=1 --duration=5
```

`--duration=5` 是测试时长设置。复核统计使用该轮实际记录的总时间。下面为方便手算，假定测量区间恰好 5 秒，之前的准备与预热各自独立记录。

{{< timeline >}}
title: "一次带宽测试的计时边界"
unit: "秒"
ticks: [0, 1, 2, 4, 6, 7]
tracks:
  - name: "准备"
    bars: [[0, 1, "连接"], [1, 2, "预热"]]
  - name: "统计"
    bars: [[2, 7, "记录完成批次与持续时间"]]
steps:
  - title: "开始前"
    detail: "在这个教学例子里，建连和预热不计入正式分母。"
    at: 1
  - title: "t0"
    detail: "从第 2 秒开始测量，记下起始计数。"
    at: 2
  - title: "t1"
    detail: "第 7 秒结束，分母是 7 − 2 = 5 秒。正式测量应核实跨边界操作如何计入。"
    at: 7
{{< /timeline >}}

## 从八列输出复算一行

标准输出格式见 [`printStatsHeader` 与 `printStats`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/benchmark/utils.cpp#L317-L358)。下面按输出顺序解释，手算值来自假设的 10000 批全部成功，未表示具体机器的性能。

| 列 | 含义或本例数值 |
|---|---|
| BlkSize (B) | 65536 |
| Batch | 16 |
| BW (GB/s) | 总字节除以总时间，约 2.097152 GB/s |
| Avg Inst GB/s | 瞬时带宽样本平均值，不能只凭总量反推 |
| Avg Lat (us) | 总时长乘线程数再除以样本数，本例 500 µs |
| Avg Tx (us) | 传输耗时样本的平均值 |
| P99 Tx (us) | 传输耗时样本的第 99 百分位 |
| P999 Tx (us) | 第 99.9 百分位，需要足够的样本量 |

```python
block, batch, operations = 65536, 16, 10_000
duration_us, threads = 5_000_000, 1
byte_count = block * batch * operations
gb_per_second = byte_count / 1e9 / (duration_us / 1e6)
average_us = duration_us * threads / operations
assert round(gb_per_second, 6) == 2.097152
assert average_us == 500
```

变更批量时，除吞吐外还要记录单次提交等待、传输时间和失败数。NUMA 对照也只改一个条件。例如线程一直绑定域 0，第一次把缓冲放在域 1，第二次改放域 0，并保留网卡、消息大小与并发。若同时移动线程和缓冲，就难以归因。[分片与排队实验](/mooncake/09-performance/03-tuning-guide/)

## 网络数据如何与服务结果对照

先对照[独立读者实验](/mooncake/10-deployment/01-deployment-guide/)确认 Store 位置查询、对象长度和实际读回内容。再把模型、并行度、到达率、冷热状态、重复前缀一起写入推理实验记录。

[上游 SGLang 报告中 Traffic Request Rate 为 4.0 的一组结果](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/performance/sglang/sglang-benchmark-results-v1.md#L154-L165)采用 Qwen2.5-7B-Instruct-GPTQ-Int4、TP=2、200 条提示、输入 2048、输出 512。这里只摘取三个指标。

| 配置 | 输出吞吐，token/s | 平均 TTFT，ms | P99 ITL，ms |
|---|---:|---:|---:|
| 1P1D | 1215.17 | 1111.94 | 19.72 |
| 两个聚合实例 | 1223.03 | 310.01 | 294.89 |

这组对照里，分离配置的输出间隔尾部更短，首 token 的平均等待却更长。两边的输出吞吐接近。评估实际收益时要同时检查首 token 和后续 token 的服务目标。若关心的是跨请求复用，再阅读[共享池实验](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/performance/vllm/vllm-v1-mooncake-store.md)，不要把不同模型上的两组数字拼成一次带宽归因。
