---
title: "一条存储管线如何组装和执行"
description: "沿 Host 命中的 A 和文件供数的 B，区分固定管线组成与每个分片实际走过的路径。"
weight: 5
---

`UcmPipelineStore` 让上层用同一组查询、加载、写出和等待接口访问不同的存储路径。配置里的 `store_pipeline` 是已注册组合的名字。Python 的 builder 按该名字装配对应原生后端，调用方无须自己串起每次拷贝。[注册表与实现](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/pipeline/connector.py)

假设已经为两个分片指定了目标 D0、D1。管线名相同，并不意味着每次读都经过整条路径。

{{< stateboard >}}
title: "一次加载，两个数据来源"
rows: ["步骤", "分片 A", "分片 B"]
steps:
  - title: "查询完毕"
    detail: "A 的主机副本已可读，B 需要从文件读取。"
    cells: [["来源", "中间状态", "目标"], ["Host", "·", "·"], ["文件", "·", "·"]]
    focus: [[1, 0], [2, 0]]
  - title: "按需取数"
    detail: "A 可以复制到 D0。B 的主机缓冲要先由文件填充。"
    cells: [["来源", "中间状态", "目标"], ["Host", "已复制", "D0"], ["文件", "填充中", "·"]]
    focus: [[1, 2], [2, 1]]
  - title: "确认完成"
    detail: "B 再复制到 D1。等待该任务成功完成后，才可一起使用两份数据。"
    cells: [["来源", "中间状态", "目标"], ["Host", "已复制", "D0"], ["文件", "已复制", "D1"]]
    focus: [[1, 2], [2, 2]]
{{< /stateboard >}}

## 以 Cache + POSIX 为例

1. `lookup_on_prefix` 查询已保存的连续块范围，`load_data` 或 `load` 接收实际目的数据描述。
2. 命中主机的 shard 可以直接复制；其他 shard 需要等下层数据进入可传输缓冲。`wait` 等待传输任务，`check` 用于查询完成状态。
3. 写出时，`dump_data` 或 `dump` 接收源缓冲描述；设备缓冲和中间缓冲的回收以实际任务的完成条件为准。

```yaml
ucm_connectors:
  - ucm_connector_name: UcmPipelineStore
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: /mnt/test
      posix_capacity_gb: 32
      posix_io_engine: psync
```

## 确认组合确实存在

在 v0.9.1 注册表中能找到 `Cache|Posix`、`Cache|Ds3fs`、`Cache|Compress|Posix`、`Mooncake|Posix` 等具体名字。需要 NFS 时区分 POSIX 后端使用已经挂载的 NFS 目录与独立 NFS store 接口。`Cache|NFS` 并未注册为这版的管线名。不同构建能加载哪些库，还要核对发行环境。[注册表](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/pipeline/connector.py) · [发布的基线配置](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/examples/ucm_config_example.yaml)
