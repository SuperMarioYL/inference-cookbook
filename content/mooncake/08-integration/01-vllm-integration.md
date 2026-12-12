---
title: "vLLM 的直传与共享 Store 两种接法"
weight: 1
description: "先给代理发一次真实请求，再用兼容模型和独立实例检验 Store 前缀读回。"
---

`MooncakeConnector` 把同一个请求的 KV 在 prefill 和 decode 两端直接交接。`MooncakeStoreConnector` 把 KV 放进共享存储，供引擎按前缀重新读取。这两个名字分别选择不同的数据路径。[路径对照](../02-architecture/02-request-lifecycle.md)

## 在两台主机间直传

以下片段采用 v0.3.14 集成指南中的 vLLM V1 接口。两台机器需安装支持该 connector 的同一 vLLM 版本、匹配设备的 Mooncake 包和同一模型。下面的命令分别在 P 和 D 主机执行。

```bash
# P 主机
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8010 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'
# D 主机
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8020 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer"}'
```

路由器负责生成 `transfer_id` 并把 P 的 bootstrap 地址带给 D。用与已安装 vLLM 相同版本的源码 checkout，在该目录启动配套示例代理。以下 `P_HOST` 和 `D_HOST` 为两台可达主机的地址，8998 为 P 的默认 bootstrap 端口。

```bash
python examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py \
  --port 8000 --prefill "http://${P_HOST}:8010" 8998 --decode "http://${D_HOST}:8020"
```

在代理所在主机发一条带重复手册的请求。示例用 Python 生成 JSON，`P_HOST` 与 `D_HOST` 已在启动代理前设置。实际 token 数由模型分词器决定。

```bash
python3 - <<'PY' > manual-request.json
import json
prompt = "安装完成后，先检查服务状态，再提交测试请求。" * 256
print(json.dumps({
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [{"role": "user", "content": prompt + "安装后先做什么？"}],
    "max_tokens": 16
}, ensure_ascii=False))
PY
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @manual-request.json
```

对照 [v0.30.0 的代理入口](https://github.com/vllm-project/vllm/blob/v0.30.0/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py#L315-L367)核对两端实际传输记录。只看到正确生成文本时，还要排除 D 端重算。[上游直传部署与代理约定](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/integrations/vllm/disagg-prefill-decode.md)

## 由 Store 共享前缀

先用 [put/get](../00-beginner-guide/03-quick-start-tutorial.md)验证 Store 并保证池中有节点贡献空间。按固定版配置填写 Master 地址、元数据握手方式、所用网卡和 buffer 容量。已安装该 connector 的 vLLM 实例可用 `kv_both` 读写同一池。

如果沿用[单机共享服务](/mooncake/10-deployment/01-deployment-guide/)，下面是按 [vLLM v0.30.0 的 Store 解析器](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py#L149-L212)编写的同机 TCP 配置示例，保存为 `mooncake_config.json`。它假定有独立进程持续提供足够的池容量，推理 rank 自己不贡献空间。示意值不保证容纳任意模型与并发。

```json
{
  "mode": "standalone-store",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "127.0.0.1:50051",
  "protocol": "tcp",
  "device_name": "",
  "global_segment_size": 0,
  "local_buffer_size": 268435456
}
```

以下共享池实验与上面的代理实验分开运行。两名实例应使用独立的可用设备和服务端口，指向同一可达的 Master。跨机时替换回环地址，检查数据端点和内存布局兼容。

```bash
export MOONCAKE_CONFIG_PATH="$PWD/mooncake_config.json"
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'
```

用一个实例预热，再让另一个实例读取相同长前缀。检查外部命中块和网卡或读回字节。同实例再次发送相同请求还可能命中显存中的前缀缓存。[Store 配置与生产者、消费者示例](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/integrations/vllm/kv-cache-storage.md)

| 实验 | 对齐标识 | 成功证据 |
|---|---|---|
| 同一请求直传 | 代理生成的 transfer ID | 两端源块与目标匹配、非零实际搬运、接收无错误 |
| 换实例复用 | 相同模型、兼容布局、相同的完整前缀块 | 写者发布、读者外部命中并回填，实际预填充量减少 |

如果关心引擎如何决定哪些 token 可以跳过计算，可以从 [vLLM 的 KV 缓存查询](/vllm/03-core-modules/02-kv-cache-manager/) 读起，再对照 [UCM 的外部前缀缓存示例](/ucm/01-overview/03-quick-start/) 看另一种连接方式。
