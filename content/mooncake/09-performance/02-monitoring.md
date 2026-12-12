---
title: "监控与可观测性"
weight: 2
description: "区分 Master 与读客户端的采集端口，用微秒直方图计算按实例分组的五分钟 P99。"
---

一次 Store Get 包括位置查询和数据读取。Master 的指标可以告诉你池子使用了多少空间，负责读取的客户端更适合回答这次传输用了多久。若要确认长提示是否更快，还要把客户端指标与推理侧 TTFT 对照。

## 先确认抓取的是哪一个进程

{{< trace >}}
title: "一次 Get 与两处指标"
actors: ["读取者", "Master", "持有者", "采集器"]
steps:
  - from: 0
    to: 1
    label: "查询 K"
    detail: "Master 查找可读副本，记录相应控制面信息。"
  - from: 1
    to: 0
    label: "返回位置"
    detail: "拿到描述仍不能说明字节已在读者缓冲中。"
  - from: 2
    to: 0
    label: "读回字节"
    detail: "本例从一个内存副本取回。读取侧记录相应的传输量与耗时。"
  - from: 3
    to: 1
    label: "抓取 Master"
    detail: "访问 Master 自己的指标端口，例如 9003。"
  - from: 3
    to: 0
    label: "抓取读客户端"
    detail: "若读取进程启用了客户端 HTTP 指标，采集器另行请求它的指标地址。"
{{< /trace >}}

按[v0.3.14 观测说明](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/getting_started/observability.md)，Master 管理 HTTP 默认在 9003。`/metrics/summary` 便于人工查看，Prometheus 抓取 `/metrics`。Python 客户端的 HTTP 端点默认未启动，若需采集，在该读进程现有的 `store.setup(...)` 参数中加入 `enable_client_http_server=True, client_http_port=9300`。读进程必须在抓取时仍运行，多个本地客户端要分别选择空闲端口。

```bash
curl -fsS http://127.0.0.1:9003/metrics/summary
curl -fsS http://127.0.0.1:9300/metrics |
  grep -E '^mooncake_transfer_(get_latency|read_bytes)'
```

在 `mooncake_store_service` 上开启客户端端点只能看到该进程自己的活动。独立 Python 读者不会自动把样本转送给它。若端点可访问却报告指标不可用，检查 `MC_STORE_CLIENT_METRIC` 是否被关闭。

## 从微秒桶得到毫秒 P99

[客户端的 `mooncake_transfer_get_latency`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/include/client_metric.h#L94-L110) 是以微秒计的 Get 传输耗时直方图。Batch Get 有另一组桶。若监控系统为这些读进程使用任务名 `mooncake-reader`，一台实例最近五分钟的 P99 可以这样估计。

```promql
histogram_quantile(
  0.99,
  sum by (instance, le) (
    rate(mooncake_transfer_get_latency_bucket{job="mooncake-reader"}[5m])
  )
) / 1000
```

保留 `le` 才能按桶重建分布，保留 `instance` 才能追到具体读者。除以 1000 后，Grafana 面板单位选毫秒。若本业务的示例门槛是 10 ms，告警对同一表达式用 `> 10`。直接对原始微秒结果比较时才用 `> 10000`。合并多个读者的分布应先聚合桶，再求分位数，不能把各自的 P99 做平均。

## 指标相互矛盾时先问三个问题

1. 如果 Master 查到副本而客户端没有读取字节，核实读操作是否在其他进程、其他介质或本地复制路径完成。
2. 如果缓存命中数增长但首 token 变慢，核对命中计数的分母、回填等待和引擎排队。对象命中比例与 token 命中比例不同。
3. 如果监控端口在线但客户端心跳指标缺失，先确认该进程是否贡献存储。只发请求的读者可能没有启动存储心跳，空样本不能当作状态 0。

在[三进程实验](/mooncake/10-deployment/01-deployment-guide/)保持固定 key 和内容，先确认真实返回结果，再观察该窗口内的样本数是否增长。没有新样本时，不应将空的分位值解释为零耗时。
