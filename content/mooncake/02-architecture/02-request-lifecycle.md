---
title: "同一批 KV 块的两条路径"
weight: 2
description: "用交接标识、对象键和设备块号区分一次 P/D 直传与跨请求的 Store 读取。"
---

预填充实例 P 算完手册的前缀，接下来有两种需求。一种让 D 接着回答这一次提问，另一种让其他实例在下一次提问时找回同一份缓存。图中直传用 T7 标识这次交接，共享池用 K 表示一个兼容的缓存对象键。具体键通常包含模型、布局、分组和块哈希等信息。

{{< mechanism "mooncake-transfer" >}}

## 两种路径如何对账

| 观察点 | 同请求直传 | 跨请求读 Store |
|---|---|---|
| 关联标识 | 双方 connector 约定的 transfer ID | 租户和对象键，另查所选副本 |
| 谁持有字节 | P 的已注册源区，D 的本地目标 | Store 的副本持有者，读取实例的目标槽 |
| 哪一步允许使用 | 完成所需传输、检查错误、满足模型执行条件 | 写者发布可读副本，读者查到、取回并回填 |
| 典型误判 | D 自行重算也能给出正确答案 | 同一实例再次请求可能直接命中本地显存 |

[vLLM v0.30.0 示例代理](https://github.com/vllm-project/vllm/blob/v0.30.0/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py#L251-L305)给两条 HTTP 请求使用相同的 `X-Request-Id`，再生成带 `xfer-` 前缀的交接标识。连接器用 [`transfer_id` 对齐双方记录](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py#L1291-L1306)，P 和 D 的本地请求 ID 各自记账。

## 用 48 个输入位置核对一次交接

假定每块 16 个位置，P 的源块是 7、11、12。D 已经有第一块，剩下两块使用 31 和 32。直传时，按 transfer ID 检查哪两块实际交付、目标是否有效。共享池路径则要分别记录 Store 里的连续命中量、本地已有量和实际读取字节。两种情况下，理想的新增读取量都只对应 32 个位置。

共享池的 Master 管理副本描述和可读性，实际字节由持有者提供。可继续读[源码中的直传顺序](/mooncake/12-code-walkthrough/01-prefill-request-trace/)、[Store 的对象生命周期](/mooncake/12-code-walkthrough/03-kvcache-lifecycle/)和[固定版本集成指南](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/integrations/vllm/disagg-prefill-decode.md)。
