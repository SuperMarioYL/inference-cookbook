---
title: "聚合、P/D 分离与部署环境"
weight: 5
description: "区分执行模式与服务发现环境，按相同设备总数比较聚合和分离的单请求成本。"
---

部署时先确定一条请求由多少类 worker 执行，再决定这些实例通过什么环境发现彼此。单机也能演示分离，Kubernetes 也能运行聚合 worker。

| 部署环境举例 | 聚合执行 | 分离执行 |
|---|---|---|
| 单机文件发现 | 前端和 worker 共用发现目录 | 在同一台机器的不同设备上分别运行 P、D，另配交接通道 |
| Kubernetes | 对照 Pod 就绪和已注册实例 | 分别检查 P、D 的副本和两池间传输可达性 |

同一组设备和同一条请求的假设时间如下。为了看清交接成本，先假设两种运行方式的排队和计算时间相同，传输不能与本请求的解码重叠。两卡聚合时这条请求只占一名 worker，另一名可处理其他请求。两卡分离时两阶段各用一张卡。

{{< timeline >}}
title: "相同计算量下，单条请求多等哪一段"
unit: "毫秒"
ticks: [0, 6, 8, 14, 16]
tracks:
  - name: "聚合"
    bars: [[0, 6, "预填充"], [6, 14, "解码"]]
  - name: "分离"
    bars: [[0, 6, "P"], [6, 8, "传"], [8, 16, "D"]]
steps:
  - title: "P 完成"
    detail: "聚合实例可以直接开始解码。分离路径先要完成交接。"
    at: 6
  - title: "D 到齐"
    detail: "D 已经能使用目标块，随后执行八毫秒的解码。"
    at: 8
  - title: "看总时间"
    detail: "本例分离多用 2 ms。两池并行带来的收益要放到多请求下另测。"
    at: 16
{{< /timeline >}}

从[单机聚合示例](/dynamo/06-python-sdk/05-cli-tools/)起步，再决定是否需要拆开 P 和 D。长提示词挤压 decode、两阶段资源比差异较大时分离值得测量。交接 KV 需要额外设备、带宽和协调时间。应在相同的输入长度、并发和模型精度下比较 TTFT 与逐 token 延迟。

## 比较请求路径与扩容单位

| 问题 | 聚合 worker | 分离的 P 与 D |
|---|---|---|
| 增加副本后谁能使用新资源？ | 新副本可以处理完整请求。 | 取决于新增的是预填充还是解码，另一个池仍可能是瓶颈。 |
| 相同前缀能在哪里复用？ | 在被选中的 worker 上查询本地缓存。 | P 和 D 可使用各自可见状态，数据交接还取决于后端。 |
| 延迟应拆成哪些部分？ | 排队、预填充、逐步解码。 | 两池各自的排队、工作及中间的传输和同步。 |

## 对照官方启动脚本

聚合脚本启动 frontend 与一个 worker。再看分离脚本，按 P、D 对照设备、`disaggregation-mode`、`kv_role`、事件端口与侧信道端口。从同一个请求 ID 找出 P 完成时间、D 的 KV 就绪时间和首个输出，可以估计端到端交接等待。跨机需校准时钟，并单独查看实际拷贝的起止点。

[部署与发现](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md) · [聚合示例](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/examples/backends/vllm/launch/agg.sh) · [分离示例](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/examples/backends/vllm/launch/disagg.sh)
