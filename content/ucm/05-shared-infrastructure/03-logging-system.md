---
title: "把日志对应到请求、worker 和缓存块"
description: "用交错的两个请求说明同一任务号为何可能指向不同进程，再按块号和时间范围关联回填记录。"
weight: 3
---

v0.9.1 的 `ucm.logger` 从 `UCM_LOG_LEVEL` 读取日志级别；如果未设置，会尝试 `UC_LOGGER_LEVEL`。默认级别为 info。`UCM_LOG_PATH` 决定文件位置，默认是启动进程目录下的 `log`。容器内多进程运行时，应事先确定该目录可写、日志卷可在主机读取。[Python 日志入口](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/logger.py)

```bash
export UCM_LOG_LEVEL=debug
export UCM_LOG_PATH=/tmp/ucm-trace
mkdir -p "$UCM_LOG_PATH"
```

在同一进程环境启动推理，记录模型、rank、请求到达时刻和后端配置。先定位 connector 创建，再找 lookup、load 与 dump 的先后关系。多 rank 同时输出时，按 rank 和请求分组，再按时间对照。一个请求返回了文本，既可能来自设备命中，也可能来自外部回填或重新计算，因此还要核对命中与加载指标。[指标定义](./02-metrics-observability.md)

## 从交错输出中还原一项任务

以下是把观测结果整理成表后的示意，字段来自不同层，原始日志不一定在一行里打印全部标识。

| 顺序 | 请求与进程 | 观察 |
|---|---|---|
| 1 | B，调度侧 | 前缀命中两个外部块，目标为 19、8 |
| 2 | C，worker 0 | 另一次提交也使用了任务号 7 |
| 3 | B，worker 1 | 根据 B 的映射提交任务 7 |
| 4 | B，worker 1 | 同一任务的等待成功，目标块可供模型读取 |

只搜数字 7 会把两次提交混起来。先用服务实例和进程号限定任务编号的范围，再把块号、请求号及时间窗口放在一起。若执行端没有打印请求号，回到 [build_connector_meta](../04-vllm-integration/01-connector-interface.md) 关联本批的目标地址。证据不足时只报告这一批任务的状态，不把它归给任意一个请求。

运行时通过一次后端初始化建立日志 bridge，在进程退出时 flush。`UCM_LOG_MAX_FILES` 与 `UCM_LOG_MAX_SIZE` 配置轮转。定位失败时先确认日志路径、级别和挂载状态，随后再提高单个实例的记录量。
