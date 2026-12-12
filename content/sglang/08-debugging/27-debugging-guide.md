---
title: "调试指南"
weight: 1
description: "围绕同一个请求标识核对日志、进程和源码断点，从最后成功的一步选择下一项检查。"
---

调试一条迟迟没有回复的请求，先找到最后一次能证明它仍在推进的事件。前端已经接收，不代表调度器已经准入。设备生成了一个 ID，也不代表反分词器已经有字可以发送。

## 先获得可重复的输入

按[快速开始](/sglang/01-getting-started/02-quick-start/)选定模型，以单条短请求作为对照。记录 SGLang 版本、设备、完整启动参数、是否开启流式及返回的模型名。以下示例让 shell 保存服务的标准输出与错误输出，同时启用服务指标。运行前确认本机 30000 端口未被其他服务占用。

```bash
sglang serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 30000 \
  --log-level debug --enable-metrics 2>&1 | tee -a server.log
```

这里的 `server.log` 是当前命令写出的文件。默认不会自动记录所有请求内容。仅在隔离的测试环境中，使用无敏感信息的输入验证额外请求日志，具体开关见[运行观测说明](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/observability.mdx)。Prometheus 的 `/metrics` 返回聚合指标，不能用它还原一条连接的全部事件。

## 一个请求跨越哪些断点

{{< trace >}}
title: "R7 的最后一次推进在哪里"
actors: ["前端", "调度进程", "模型执行", "反分词"]
steps:
  - from: 0
    to: 0
    label: "收到 R7"
    detail: "确认外部请求和内部 rid 的对应。记录前端 PID、消息模板与输入长度，不记录正文也能做关联。"
  - from: 0
    to: 1
    label: "分词完成"
    detail: "同一 rid 的输入进入调度。若迟迟未入批，检查排队、缓存和可用行。"
  - from: 1
    to: 2
    label: "提交第 12 批"
    detail: "用批号和 rank 检查设备输入行。模型执行在某些配置下与调度位于同一进程。"
  - from: 2
    to: 1
    label: "取回输出"
    detail: "核对这一批是否真的有属于 R7 的新 ID，分块中间轮可能没有。"
  - from: 1
    to: 3
    label: "提交反分词"
    detail: "只有达到发送条件的增量才进入此路径。"
  - from: 3
    to: 0
    label: "交回前端"
    detail: "若文字已经送到前端，继续检查流式封装、代理缓冲和客户端。"
{{< /trace >}}

| 最后看到的状态 | 下一处观察入口 |
|---|---|
| HTTP 已接收 | [generate_request](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L895) 中的单条状态与输入 ID |
| 已经投递 | [调度循环](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py#L2026-L2056) 的 plan.batch_to_run |
| 某个 rank 已进入前向 | [ModelRunner](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/model_runner.py#L1963) 和其他 rank 的最后一次通信 |
| 新 ID 已产生 | [反分词状态](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/detokenizer_manager.py#L393-L427) 中的偏移与终止标志 |
| 已经发出文字 | [前端接收与通知](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/tokenizer_manager.py#L2774-L2787) 及客户端事件 |

## 把日志放到同一条线上

以下是为练习检索而构造的日志，字段名是示例约定。实际部署可从已有 trace、断点或调试输出中整理出相同的几列。时间单位为相对同一基准的毫秒，无法对齐时钟时只比较各自进程内的时间差。

```python
records = [
    "rid=R7 stage=received ms=0",
    "rid=R8 stage=received ms=1",
    "rid=R7 stage=tokenized ms=4",
    "rid=R7 stage=scheduled ms=34",
    "rid=R7 stage=first_id ms=40",
]
events = []
for line in records:
    fields = dict(item.split("=", 1) for item in line.split())
    if fields["rid"] == "R7":
        events.append((fields["stage"], int(fields["ms"])))
for (before, a), (after, b) in zip(events, events[1:]):
    print(before, after, b - a)
assert events[-1] == ("first_id", 40)
```

运行后看到相邻间隔为 4、30、6 ms。样例缺少可见文字到达的记录，所以不能算出端到端首字延迟。若查不到 R7，先核对进程、记录级别和实际标识，避免对空样本求均值。对采用上述格式的日志，可用 `grep -F 'rid=R7 ' server.log` 精确定位。

请求仍有进度但耗时过长时，用[性能分析](/sglang/08-debugging/28-profiling/)对齐采样窗口。若已出现错误，保留最早的异常及其上下文，按[故障阶段](/sglang/08-debugging/29-troubleshooting/)检查。
