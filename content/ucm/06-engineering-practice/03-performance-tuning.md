---
title: "把外部缓存收益拆成命中、传输和计算"
description: "构造冷前缀、设备命中与外部命中三组对照，按共同时间轴区分读取总时长和实际等待。"
weight: 3
---

给同一模型准备三组同长度请求：冷前缀、仍在 HBM 的热前缀，以及已离开 HBM 但仍在外部存储的前缀。让三组使用同一并发、输出长度和采样设置。每组分别记录 TTFT、中尾分位的读取耗时、传输字节，以及未命中的 token 数。

先通过[相同时间窗口的增量](../05-shared-infrastructure/02-metrics-observability.md)判断分组是否成立。冷组没有可复用前缀。设备热组应看到 HBM 命中。外部热组要看到 UCM 命中与实际加载，并确认 HBM 没有抢先覆盖这段输入。

## 算出真正让首 token 变慢的等待

下图是假设值，三组从同一时刻开始，省略相同的排队和后处理。外部热组有 5 ms 的独立工作可与 8 ms 读取重叠，它还需要 2 ms 的后续计算。冷组需要 14 ms，设备热组只需做 5+2 ms 的工作。

{{< timeline >}}
title: "三组请求的首个输出何时就绪"
unit: "毫秒"
ticks: [0, 5, 7, 8, 10, 14]
tracks:
  - name: "冷组"
    bars: [[0, 14, "完整前向"]]
  - name: "设备热"
    bars: [[0, 5, "前段"], [5, 7, "末段"]]
  - name: "外部读"
    bars: [[0, 8, "读取 8 ms"]]
  - name: "外部算"
    bars: [[0, 5, "前段"], [8, 10, "末段"]]
steps:
  - at: 0
    title: "读取和独立工作同时开始"
    detail: "外部读、外部算是同一请求的两条轨道。"
  - at: 5
    title: "前段结束"
    detail: "数据还有 3 ms 才到，这段空白才是未被覆盖的等待。"
  - at: 7
    title: "设备热组完成"
    detail: "设备数据已在位，前段和末段可以相接。"
  - at: 8
    title: "外部读取完成"
    detail: "依赖数据的末段现在开始。"
  - at: 10
    title: "外部热组完成"
    detail: "相对设备热组，多等了 3 ms。相对冷组，本例仍节省 4 ms。"
  - at: 14
    title: "冷组完成"
    detail: "核算差值后，再用真实执行时间线检查依赖和重叠条件是否成立。"
{{< /timeline >}}

## 按观测结果选下一项实验

|现象|下一步测什么|可能需要调整的部分|
|---|---|---|
|HBM 热请求快，外部热请求慢|load 的字节数和等待时间；Host 与 POSIX 实际供数份额|存储介质、传输、Host 缓冲|
|未出现外部命中|共同前缀是否形成完整块；是否已有设备命中|测试流量、tokenizer 与块尺寸|
|高并发的 p99 恶化|队列、I/O 并发、设备空闲时间；冷请求是否挤占写入|入流并发、后端执行队列|
|命中提高但答案变化|同模型完整重算结果、layout、rank 和读回的数据|缓存键/布局或稀疏模型配置|

## 有出处的参考值

上游 Pipeline Store 示例在关闭 HBM 缓存、设定 SSD 80% 命中的条件下测 QwQ-32B 和 DeepSeek-R1-awq。QwQ-32B、4×H100、输入长度 8,000、并发 1 时，表中完整计算为 350.47 ms，SSD80% 为 228.27 ms。换用其他设备、模型或负载，应先重复同一对照再量化收益。[实验条件与完整数据](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/docs/source/user-guide/prefix-cache/pipeline_store.md)

## 让每次改动有可解释的结果

先调预留容量和 I/O 路径，再考虑逐层加载或其他模型特性。增加 Host cache 时记录源自 POSIX 的读取份额有无下降；调整逐层等待时同时观察模型前向停顿和 GPU 利用率；改稀疏比例时加入质量评估。每轮保存完整配置和测试输入。[指标定义](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/docs/source/user-guide/metrics/metrics_list.md) · [配置入口](./02-configuration-reference.md)
