---
title: "用一次请求定位集成问题"
description: "分开准备冷请求、目标请求和完整重算对照，在同一目标请求中定位调度到执行的第一个缺口。"
weight: 6
---

先准备同一份手册的两个问题。日志用三组记录，排查时只追目标请求 B。这样可以把历史数据的来源、回填路径和模型本身的行为分开。

| 请求 | 准备与操作 | 留下的证据 |
|---|---|---|
| A | 冷前缀，先算手册和问题一 | 哪些键写出、后端是否已可读 |
| B | 同手册换问题二，设备副本不可用 | 新增命中、目标块、元数据、加载完成与输出 |
| 对照 | 保持 B 的完整输入和采样条件，禁用复用或在隔离环境全算 | 完整前向输出，避免拿问题一与问题二的答案互比 |

给每条记录加请求号、worker rank、模型和实际 YAML。按[接口时序](./01-connector-interface.md)追 B，在第一处缺失的交接停下来。

|停在哪里|去哪里看|要查的状态|
|---|---|---|
|启动时没有创建 UCMConnector|环境与版本补丁|`ENABLE_UCM_PATCH` 是否在启动进程中；worker 实际导入的模块路径|
|查不到预期前缀|调度侧匹配|token 序列、完整块数、本地先命中的 token 和实际后端 namespace|
|查到但没有回填|元数据与 worker|`update_state_after_alloc` 后记录的目标块、`build_connector_meta` 中的加载任务|
|提交了加载，模型还在等待|存储任务和目的张量|回调完成状态、各 rank 的 layout、是否有尚未满足的逐层等待|

在匹配版本的源码中按符号定位，行号会随修复变动。若只看调度端，容易把“已发起”误判成“可消费”。

```bash
rg -n 'def (get_num_new_matched_tokens|update_state_after_alloc|build_connector_meta|start_load_kv|wait_for_layer_load|get_finished)' ucm/integration/vllm
rg -n 'def (lookup_on_prefix|load_data|dump_data|wait|check)' ucm/store
```

把同一问题在完整重算和外部回填两种路径下各运行一次，同时检查答案与指标，可以区分一般推理错误和回填引入的问题。[Connector 源码](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/integration/vllm/ucm_connector.py) · [已知的加载问题](./05-patch-anatomy.md)
