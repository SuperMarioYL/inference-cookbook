---
title: "P/D 分离中的 NIXL 传输"
weight: 5
description: "将交接描述、目标分配、实际传输与可消费分开观测，核对 NixlConnector 的两端配置。"
---

预填充与解码位于不同 GPU 时，P 上形成的 KV 需要出现在 D 可以使用的内存中。Dynamo 传递这个请求的交接元信息。vLLM 的 `NixlConnector` 与 NIXL 在后端协调数据传输。单机文件发现、默认 TCP RPC 和 KV 传输解决的是不同问题。

## 一次交接经过哪些状态

{{< mechanism "dynamo-transfer-ready" >}}

同一逻辑位置在两块 GPU 上可以有不同的物理编号。P 的 7、9 对应 D 的 2、4。虚线标识控制信息或尚未执行的映射，实线标识 KV 数据方向。D 拿到连接和源块描述后还要预留本地槽，等连接器确认本次读取满足就绪条件。P 何时释放源块由发送侧协议决定。

假设这里只观察一个 rank 的一个内存区域，每块连续有效数据 256 KiB，全部传输两个完整块，需要读回 512 KiB。若日志只见到交接参数，不能据此记入这 512 KiB。若只复制了第一块，第二个目标还不能交给依赖它的模型步骤。真实布局可能需要对每层、区域和参与 rank 分别统计。

## 对照官方双 GPU 脚本

| 脚本中观察的内容 | 在现场核对什么 |
|---|---|
| P 的 `--disaggregation-mode prefill` 与 `kv_producer` | 使用哪一块 GPU、哪个模型、哪些块可以提供给远端。 |
| D 的 `--disaggregation-mode decode` 与 `kv_consumer` | 目标设备能否建立连接、收到与该请求对应的数据。 |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` 与两侧系统端口 | 两端元信息能否互通，多个实例有无端口冲突。 |
| P 的 KV 事件配置 | 事件供路由和索引观察，日志中的“已发布”不能替代传输完成通知。 |

估算流量时，用本次迁移 token 数乘以当前布局下的每 token 字节数，再算上块对齐与元数据。对照连接器日志可找到实际使用的传输插件与路径。Dynamo 的 TCP 请求平面另行承载组件间 RPC。

[vLLM 双 GPU 启动脚本](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/examples/backends/vllm/launch/disagg.sh) · [后端交接契约](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/disaggregated-serving.md) · [运行时通信平面](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md)
