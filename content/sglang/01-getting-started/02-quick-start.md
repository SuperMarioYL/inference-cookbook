---
title: "用 SGLang 0.5.23 启动文本服务"
weight: 2
description: "分别在 Linux CUDA 与 Apple Silicon 上启动 Qwen3-0.6B，核对模型名、非流式响应和原生接口的返回值。"
---

先按设备选择一条安装路径。两条命令都占本机 30000 端口，只需启动其中一个服务。下面固定 SGLang 0.5.23、模型名 `Qwen/Qwen3-0.6B` 和同一个加法问题，便于逐层核对。

| 环境 | 先核实 | 在哪里观察 |
|---|---|---|
| Linux NVIDIA | GPU 可见、驱动兼容、模型可下载 | 服务启动日志和 HTTP 模型列表 |
| Apple Silicon | 系统、Python、MLX 依赖和完整权重 | 初始化日志包含 MlxModelRunner，随后验证同一端点 |

下面用 Qwen3-0.6B 验证单 GPU 的 HTTP 入口。0.5.23 的 NVIDIA 发行环境使用 CUDA 13，Python 安装要求 3.11 或更高。请先确认 Linux 驱动兼容、GPU 对环境可见且模型可下载。使用其他设备时，查对应平台的安装页。

## 在 NVIDIA CUDA 环境启动

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --prerelease=allow 'sglang==0.5.23'
sglang serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 30000
```

特定 CUDA 构建需要使用官方安装页列出的 wheel 索引。服务就绪后，在同一台机器的另一终端使用下文“验证同一条聊天请求”中的命令。若走 CUDA 路径，可直接跳过下一节。

## 在 Apple Silicon 上使用 MLX 与 Metal

文本服务可通过 MLX 在 Apple GPU 上执行。这里按 0.5.23 的源码标签安装文本运行时。需要 Apple Silicon、macOS 14 或更新版本、Python 3.12 和 uv。这个例子使用 MLX 标准算子，不编译可选的 Metal 或多模态 Rust 扩展。[官方 Apple Metal 说明](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/hardware-platforms/apple_metal.mdx) · [该标签的 Darwin 依赖](https://github.com/sgl-project/sglang/blob/v0.5.23/python/pyproject_other.toml)

在一个新目录中获取源码，再切换到同一版本自带的非 CUDA 包配置。

```bash
git clone --depth 1 --branch v0.5.23 https://github.com/sgl-project/sglang.git
cd sglang
uv venv --python 3.12 .venv
source .venv/bin/activate
cp python/pyproject_other.toml python/pyproject.toml
SGLANG_BUILD_RUST_EXTS=none uv pip install -e 'python[srt_mps]'
```

将下面的 `MODEL_PATH` 设为本机下载完整的模型目录，包含权重、配置与 tokenizer 文件。有网络时也可以传入模型 ID，让运行时从 Hugging Face 获取文件。示例限制上下文和并发，便于首次验证。

```bash
MODEL_PATH=/path/to/Qwen3-0.6B
SGLANG_USE_MLX=1 sglang serve \
  --model-path "$MODEL_PATH" --served-model-name Qwen/Qwen3-0.6B \
  --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled \
  --context-length 1024 --max-total-tokens 2048 --max-running-requests 2 \
  --host 127.0.0.1 --port 30000
```

## 验证同一条聊天请求

服务就绪后在另一终端运行。MLX 路径还应先确认日志出现 `Initializing MlxModelRunner`。

```bash
curl -fsS http://127.0.0.1:30000/v1/models
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"What is two plus three? Reply with only the digit."}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

检查返回的模型名和 `choices[0].message.content`。如果模型列表就失败，先看进程是否仍在下载或载入权重。若只有聊天调用失败，核对请求模型名、消息格式和聊天模板。非空响应说明接口链路跑通，答案是否真为 5 是另一个检查。

在 M1 Max、macOS 27.2、Python 3.12.13、PyTorch 2.13.0 与 MLX 0.32.4 上，以本地 Qwen3-0.6B 权重实测。模型列表给出了指定名称和 1024 的上下文限制，聊天接口返回了非空 `choices[0].message.content`、正数 `usage.completion_tokens` 和 `finish_reason: stop`。完成整个在线示例后，按 Ctrl+C 退出服务。

### 用 Python 对照原生与聊天接口

若要继续比较，保持服务运行。这个客户端只用 Python 标准库。`/generate` 的 text 是原始字符串，聊天接口先应用消息模板。即使问题相同，两条路径的输入长度也可能不同。

```python
import json
from urllib.request import Request, urlopen

def post(path, body):
    req = Request("http://127.0.0.1:30000" + path,
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return json.load(response)

question = "What is two plus three? Reply with only the digit."
chat = post("/v1/chat/completions", {
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": question}],
    "temperature": 0, "max_tokens": 32,
    "chat_template_kwargs": {"enable_thinking": False},
})
native = post("/generate", {
    "text": question,
    "sampling_params": {"temperature": 0, "max_new_tokens": 32},
})
print(chat["choices"][0]["message"]["content"])
print(native["text"])
```

## 离线批量生成

在已安装 SGLang 的 CUDA 环境中，若要直接让 Python 进程持有模型，可用下面的独立脚本。先结束共用显卡的在线服务。脚本默认采用原始提示，不会自动复制前面的聊天模板与 MLX 的限制参数。

```python
import sglang as sgl

if __name__ == "__main__":
    engine = sgl.Engine(model_path="Qwen/Qwen3-0.6B")
    try:
        prompts = ["What is two plus three? Reply with only the digit.",
                   "What is two plus four? Reply with only the digit."]
        outputs = engine.generate(
            prompts, sampling_params={"temperature": 0, "max_new_tokens": 32}
        )
        for prompt, output in zip(prompts, outputs):
            print(prompt, output["text"])
    finally:
        engine.shutdown()
```

## 调整显存前先看启动日志

`--mem-fraction-static` 决定静态分配所使用的显存比例，包括权重和 KV 缓存池。此版会根据可检测到的显存和预留空间计算默认值，显存探测失败时才回退到 0.88。调低该比例给执行留下空间，同时也会降低可容纳的 KV token 数。并发限制与提示词长度同样会影响能否接收下一条请求。

想看一段一段返回的结果，在服务运行时尝试[流式请求](/sglang/02-core-architecture/04-request-lifecycle/)。需要定位不同进程时，先看[进程与状态](/sglang/01-getting-started/03-architecture-overview/)。

[安装与硬件条件](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/get-started/install.mdx) · [HTTP 快速开始](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/get-started/quickstart.mdx) · [参数默认行为](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/server_arguments.mdx)
