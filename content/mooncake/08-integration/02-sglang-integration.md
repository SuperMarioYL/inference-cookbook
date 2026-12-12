---
title: "SGLang 的 P/D 传输与 HiCache L3"
weight: 2
description: "区分同请求 P/D 直传与另一实例从 HiCache L3 读回同一前缀。"
---

SGLang 用 Mooncake 提供两种能力。P/D 部署在两个实例之间交接当前请求的 KV。HiCache 用 Mooncake Store 作为外部缓存层，使后来的请求能复用已经离开本地设备的块。

|场景|SGLang 入口|运行时看什么|
|---|---|---|
|P/D 直传|prefill / decode 的 `--disaggregation-mode`，Mooncake transfer backend|bootstrap 成功、两端关联同一请求、有实际 KV 传输|
|HiCache L3|`--enable-hierarchical-cache --hicache-storage-backend mooncake`|Store 可访问，数据实际写入 L3，后来又读回|

## 同一请求怎样直传

对照[上游多机示例](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/integrations/sglang/pd-disaggregation.md)，两个进程分别使用 `--disaggregation-mode prefill` 和 `--disaggregation-mode decode`。示例 P 的 HTTP 端口为 30000，D 为 30001，路由器通过 `--prefill` 指定 P 地址和 8998 引导端口，通过 `--decode` 指定 D 地址。核实实际生成请求在两端的关联信息，再对照设备传输完成和 D 的后续输出。

## 后续请求怎样读回 L3

假设实例 A 已经把一份手册的完整前缀写进 L3，实例 B 没有本地副本。这里按一种经过主存中转的路径画数据，省略另行协调副本的 Master 控制消息。

{{< trace >}}
title: "从 A 的设备缓存到 B 的下一次请求"
actors: ["A 设备", "A 主存", "共享 L3", "B 主存", "B 设备"]
steps:
  - from: 0
    to: 1
    label: "写回本机"
    detail: "以一组符合保存条件的完整块为例。"
  - from: 1
    to: 2
    label: "发布到 L3"
    detail: "写端提交并完成保存，其他实例才有机会复用。"
  - from: 2
    to: 3
    label: "读回 B"
    detail: "B 查询相同前缀。若本地没有命中，按预取策略从 L3 取回数据。"
  - from: 3
    to: 4
    label: "回填设备"
    detail: "B 的设备目标槽可读以后，引擎才能沿用这些位置。"
{{< /trace >}}

同一实例重复调用可能完全命中设备。若设备已驱逐而主存保留，观察到的可能只是 L2 回填。换一个没有本地前缀的实例，再核对 Store 的读取字节及 B 的目标块，才有证据说明走了 L3。

## 接入已有 Store

启动能提供给该集成使用的 Master，并检查本机或远端是否贡献了足够的 segment。以下是上游单机配置的入口，`MODEL_PATH` 指向已下载模型。容量、页大小和模型/设备匹配。

```bash
mooncake_master --enable_http_metadata_server=true
```

```bash
MOONCAKE_MASTER=127.0.0.1:50051 MOONCAKE_GLOBAL_SEGMENT_SIZE=8gb \
python -m sglang.launch_server --model-path "$MODEL_PATH" --page-size 64 \
  --enable-hierarchical-cache --hicache-storage-backend mooncake \
  --hicache-storage-prefetch-policy timeout
```

`timeout` 选择按超时约束预取等待的策略，实际等待预算还要查所用 SGLang 版本与配置。热缓存实验应区分显存命中、Host 缓存命中与 Store 命中。P/D 的启动与路由步骤另见上游双实例示例。[HiCache 快速入门](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/integrations/sglang/hicache-quick-start.md) · [P/D 直传部署](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/integrations/sglang/pd-disaggregation.md)
