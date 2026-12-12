---
title: "用两次请求验证 vLLM 外部前缀缓存"
description: "分开发送两条请求，对照异步保存、外部命中、实际加载字节和 POSIX 后端读取。"
weight: 3
---

这次只检验一个问题。关闭引擎本地前缀复用之后，第二个问题能否从 UCM 取回第一条请求保存的手册？判断依据是**外部命中和成功加载的增量**。如果还要证明经过了文件后端，则需要额外核对 POSIX 读取。

下面选用发布矩阵中的 **vLLM 0.30.0、CUDA 12.9、CPython 3.12、UCM 0.9.1**。准备支持该 CUDA 运行时的 Linux GPU 主机、本地模型目录及可写缓存目录。官方已经把匹配的后端 wheel 装进镜像，避免另行猜测 PyTorch/CUDA 组合。[运行时与 wheel 对照](https://github.com/ModelEngine-Group/unified-cache-management/releases/tag/v0.9.1)

## 启动带外部存储的引擎

把以下 YAML 存为 `ucm.yaml`。示例使用挂载进容器的 `/cache` 作为 POSIX 存储，容量配置应小于磁盘可用空间。其他参数按同版本发布示例核对。[官方配置样例](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/examples/ucm_config_example.yaml)

```yaml
enable_metrics: true
ucm_connectors:
  - ucm_connector_name: UcmPipelineStore
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: /cache
      cache_buffer_capacity_gb: 2
      posix_capacity_gb: 8
      posix_io_engine: psync
```

`MODEL_DIR` 设置为已下载、单卡可加载且支持前缀缓存的模型绝对路径，例如 Qwen2.5 指令模型。`/v1/completions` 使用固定模型名 `cookbook`。此处关闭引擎本地前缀命中，便于观察第二次请求从 UCM 读回的块数。

```bash
cache_dir=$(mktemp -d "$PWD/ucm-data.XXXXXX")
printf '本轮数据目录 %s\n' "$cache_dir"
docker run --rm --gpus all --ipc=host -p 7800:7800 \
  -e UCM_LOG_LEVEL=debug -e ENABLE_UCM_PATCH=1 -v "${MODEL_DIR:?set MODEL_DIR}:/model:ro" \
  -v "$PWD/ucm.yaml:/workspace/ucm.yaml:ro" -v "$cache_dir:/cache" \
  --entrypoint vllm ghcr.io/modelengine-group/vllm-openai:v0.30.0-cu129-ucm-0.9.1 \
  serve /model --served-model-name cookbook --port 7800 --enforce-eager \
  --max-model-len 4096 --block-size 128 --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm.yaml"}}'
```

每次启动示例使用独立目录，避免上一次运行留下热数据。目录在容器退出后仍会保留。调试日志只在实验时打开。初次安装如果尚无设备，可以先做[主机 POSIX 实验](../02-storage/03-posix-backend.md)。

## 先给保存留出可观察的边界

{{< trace >}}
title: "在两次提问之间确认写入"
actors: ["客户端", "引擎", "Host", "POSIX"]
steps:
  - from: 0
    to: 1
    label: "提问 A"
    detail: "先确认服务已加载指定的 connector，记录指标初值。"
  - from: 1
    to: 2
    label: "交出完整块"
    detail: "模型已产生手册的 KV，执行端提交写入。收到 A 的回答时，后端仍可能在工作。"
  - from: 2
    to: 3
    label: "提交文件写入"
    detail: "在独立实验中核对本轮写任务编号、分片与完成情况。"
  - from: 3
    to: 2
    label: "写任务结束"
    detail: "检查同一任务有无错误，再发送 B。文件任务结束和断电持久性是不同的保证。"
  - from: 0
    to: 1
    label: "提问 B"
    detail: "复用同一份手册，末尾改问另一个问题。"
  - from: 2
    to: 1
    label: "回填目标块"
    detail: "若 Host 副本可用，可直接复制到设备，文件读取增量可能为零。"
{{< /trace >}}

服务就绪后，把以下脚本保存为 `ask.py`，用两个命令分别发起请求。示例中问题本身很短，重复手册用于跨过 128 token 的块边界。先检查所用分词器下的输入加输出不超过 4096。

```python
import argparse
import json
from urllib.request import Request, urlopen

questions = {"A": "每周检查哪些项目？", "B": "异常应该记在哪里？"}
parser = argparse.ArgumentParser()
parser.add_argument("which", choices=questions)
args = parser.parse_args()
manual = "设备每周检查电源、温度和日志；异常情况记入维护记录。\n" * 56
payload = {"model": "cookbook", "prompt": manual + questions[args.which],
           "max_tokens": 24, "temperature": 0}
request = Request("http://localhost:7800/v1/completions",
                  data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request) as response:
    result = json.load(response)
print(result["id"], result["usage"], result["choices"][0]["text"])
```

在同一终端分两次执行下面的命令，便于复用采样函数。实验期间只向服务发送这一组请求。

```bash
ucm_snapshot() {
  curl -fsS http://localhost:7800/metrics |
    grep -E '^ucm:(gpu_hbm_hit_tokens_total|ucm_hit_tokens_total|save_bytes_total|load_bytes_total|posix_h2s_bytes_total|posix_s2h_bytes_total|connector_dump_.*errors_total|cache_backend_dump_.*errors_total)'
}
ucm_snapshot
python3 ask.py A
ucm_snapshot
```

此时转到服务端查看调试输出。对于本例的 `psync`，用 [Posix dump task(id) start running](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/store/posix/cc/trans_queue.cc#L142-L174) 识别写任务，再在**相同进程**里按编号找到 [Posix task(id,…) finished](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/store/posix/cc/io_engine_psync.h#L116-L147)。一个请求可能包含多批写入。检查本轮相关写任务都已结束，并排除文件、提交和等待错误。`finished` 本身不带成功断言。若没有可关联的日志，记为完成情况未知，先排查[日志级别和进程](../05-shared-infrastructure/03-logging-system.md)。

`save_bytes_total` 在[提交后](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/integration/vllm/ucm_connector.py#L2688-L2697)即可增长。要精确定位消费前的等待，还可在[完成回调](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/integration/vllm/ucm_connector.py#L2547-L2563)核对 `wait_dump` 返回。写任务完成的时间不能从 A 的 HTTP 响应时间推断。

```bash
python3 ask.py B
ucm_snapshot
```

## 按请求窗口对照证据

| 同实例、同标签的观察 | 可以得出的结论 |
|---|---|
| A 已提交写请求，只有保存字节增长 | 还需要核对后端完成与错误 |
| B 的设备命中为零，UCM 命中与加载字节都增加 | 支持从外部回填的判断 |
| B 还伴随 `posix_s2h_bytes_total` 增长 | 本轮有 POSIX 到主机的读取，仍可能命中文件系统页缓存 |
| B 有外部加载，文件读取无增量 | 先看 Host 是否已就绪，再检查采集是否滞后 |
| B 只返回了正确答案 | 还无法排除重新计算 |

空闲时访问 `/metrics` 只读当前已汇集的计数，部分后台结果可能到下次服务请求才出现。若需要额外请求推动采集，单独记录其输入和时间，不把它计入 B。不要把指标缺失填成零。[分母与汇集时机](../05-shared-infrastructure/02-metrics-observability.md) · [版本指标定义](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/docs/source/user-guide/metrics/metrics_list.md)

这是 GPU 服务的验证步骤。主机上两个 4 KiB 缓冲的读回结果仅覆盖存储层。
