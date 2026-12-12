---
title: "vLLM 0.33.0 源码索引"
weight: 2
description: "定位 0.33.0 的请求入口、单轮调度、缓存、设备执行与反分词断点。"
---

下面先从现象定位断点，再按模块查同一版本的相邻文件。第一次调试一条在线请求，记录进程、请求 ID 和轮次，避免把另一条请求的日志接到当前轨迹上。

| 想确认的事 | 固定版本断点 | 记录的值 |
|---|---|---|
| 哪条输入已投递 | [AsyncLLM.add_request](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/async_llm.py#L397) | 请求 ID、输入形式及采样参数 |
| 谁决定开始下一轮 | [EngineCore.step](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py#L667-L697) | 调度结果、是否另调采样 |
| 命中了多少本地 KV | [get_computed_blocks](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/kv_cache_manager.py#L266-L328) | 块组、命中数、共享边界 |
| 哪个块重新受保护 | [BlockPool.touch](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py#L792-L809) | 块号、入队状态、引用计数 |
| 请求是否恢复 | [Scheduler](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L1557-L1573) | 之前的状态、恢复列表、本轮位置数 |
| 设备用了哪个 runner | [_make_model_runner](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_worker.py#L570-L586) | 实际类型和所在模块 |
| 为什么没有文本增量 | [OutputProcessor](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/output_processor.py#L818-L833) | 新 ID、停止字符串和已发文本 |

源码中的 V1 指引擎架构。发行版本、GPU 模型执行器版本和 attention backend 是不同维度，定位问题时应一并记录启动日志和运行配置。

## 按模块展开目录

### 入口点（Entry Points）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/entrypoints/llm.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/llm.py) | Python API 入口 |
| [vllm/entrypoints/cli/main.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/cli/main.py) | CLI 入口 |
| [vllm/entrypoints/openai/api_server.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/openai/api_server.py) | OpenAI API 服务 |
| [vllm/engine/arg_utils.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/engine/arg_utils.py) | 参数解析 |

### V1 引擎（Engine）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/v1/engine/llm_engine.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/llm_engine.py) | LLM 引擎入口 |
| [vllm/v1/engine/core.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py) | 引擎核心 |
| [vllm/v1/engine/async_llm.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/async_llm.py) | 异步引擎 |

### 核心调度（Core Scheduling）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/v1/core/sched/scheduler.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py) | 调度器 |
| [vllm/v1/core/sched/request_queue.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/request_queue.py) | 请求队列 |
| [vllm/v1/core/kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/kv_cache_manager.py) | KV Cache 管理 |
| [vllm/v1/core/block_pool.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py) | 块池管理 |
| [vllm/v1/core/kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/kv_cache_utils.py) | KV Cache 工具 |

### 请求处理（Request）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/v1/request.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/request.py) | 请求数据结构 |
| [vllm/sampling_params.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/sampling_params.py) | 采样参数 |
| [vllm/outputs.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/outputs.py) | 输出数据结构 |

### Worker 执行（Worker）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/v1/worker/gpu_worker.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_worker.py) | GPU Worker |
| [vllm/v1/worker/gpu_model_runner.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_model_runner.py) | 模型执行 |
| [vllm/v1/worker/gpu_input_batch.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_input_batch.py) | 输入批处理 |

### Executor 执行器

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/v1/executor/abstract.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/executor/abstract.py) | 执行器基类 |
| [vllm/v1/executor/uniproc_executor.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/executor/uniproc_executor.py) | 单进程执行器 |
| [vllm/v1/executor/multiproc_executor.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/executor/multiproc_executor.py) | 多进程执行器 |

### 注意力机制（Attention）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/v1/attention/ops/paged_attn.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/attention/ops/paged_attn.py) | PagedAttention 接口 |
| [vllm/v1/attention/backends/flash_attn.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/attention/backends/flash_attn.py) | Flash Attention 后端 |
| [vllm/v1/attention/backends/triton_attn.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/attention/backends/triton_attn.py) | Triton Attention 后端 |

### 采样（Sampling）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/v1/sample/sampler.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/sample/sampler.py) | 采样器 |
| [vllm/v1/sample/metadata.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/sample/metadata.py) | 采样元数据 |
| [vllm/v1/sample/ops/penalties.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/sample/ops/penalties.py) | 惩罚项计算 |

### 投机解码（Speculative Decoding）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/v1/spec_decode/eagle.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/spec_decode/eagle.py) | EAGLE 基类 |
| [vllm/v1/spec_decode/draft_model.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/spec_decode/draft_model.py) | Draft Model |

### 模型实现（Models）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/model_executor/models/llama.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/llama.py) | LLaMA 模型 |
| [vllm/model_executor/models/qwen2.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/qwen2.py) | Qwen2 模型 |
| [vllm/model_executor/models/mixtral.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/mixtral.py) | Mixtral MoE |
| [vllm/model_executor/models/deepseek_v2.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/deepseek_v2.py) | DeepSeek V2 |

### 量化（Quantization）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/model_executor/layers/quantization/__init__.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/quantization/__init__.py) | 量化入口 |
| [vllm/model_executor/layers/quantization/base_config.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/quantization/base_config.py) | 量化基类 |
| [vllm/model_executor/layers/quantization/fp8.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/quantization/fp8.py) | FP8 量化 |

### 分布式通信（Distributed）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/distributed/parallel_state.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/distributed/parallel_state.py) | 并行状态管理 |
| [vllm/distributed/communication_op.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/distributed/communication_op.py) | 通信操作 |
| [vllm/distributed/device_communicators/pynccl.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/distributed/device_communicators/pynccl.py) | NCCL 通信 |
| [vllm/distributed/device_communicators/custom_all_reduce.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/distributed/device_communicators/custom_all_reduce.py) | 自定义 AllReduce |

### 配置（Config）

| 固定版本文件 | 阅读用途 |
|---|---|
| [vllm/config/vllm.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/vllm.py) | 总配置 |
| [vllm/config/model.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/model.py) | 模型配置 |
| [vllm/config/parallel.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/parallel.py) | 并行配置 |
| [vllm/config/scheduler.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/scheduler.py) | 调度器配置 |
| [vllm/config/cache.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/cache.py) | 缓存配置 |
