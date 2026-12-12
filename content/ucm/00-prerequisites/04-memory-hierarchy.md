---
title: "GPU/CPU 内存层级与数据传输"
description: "从 Host 命中和文件读取两条路径，推算回填时间，用两层时间轴与 CUDA 事件解释等待和重叠。"
weight: 4
---

把一个缓存块从文件读回后，模型还不能立刻使用它。以 `Cache|Posix` 为例，数据先进入主机内存，再复制到设备上为这次请求分配的目标块。**只有复制完成、计算流也满足相应依赖，本层才能读这个块。**

## 同一份数据的两条回程

Host 指主机内存，HBM 是这里存放设备 KV 的高带宽内存。假设同一条请求要拿回 A、B 两个分片（shard），主机上有 A 的副本，B 只在文件里。下图把两次读分开画，箭头沿数据方向。

```mermaid
flowchart TB
    subgraph host["主机"]
      A["A 已就绪"]
      B["B 等待读入"]
    end
    F["POSIX 文件"] -->|"读 B"| B
    A -->|"复制 A"| D0["设备槽 0"]
    B -->|"就绪后复制 B"| D1["设备槽 1"]
    D0 -->|"可读"| L["模型本层"]
    D1 -->|"可读"| L
```

若直接命中引擎的设备前缀缓存，连这两次主机到设备的复制也可以省掉。相反，外部查询返回“存在”只能说明找到了可用副本。要判断实际走了哪条路，应核对[加载字节和后端分片数](../05-shared-infrastructure/02-metrics-observability.md)。

### 主机和设备之间经过什么

| 路径 | 先确认什么 | 可观察的成本 |
|---|---|---|
| 文件到主机 | 文件系统、挂载点、页缓存、I/O 引擎 | 排队、打开文件、读取和等待 |
| 主机到设备（H2D） | 内存是否固定、目标地址、PCIe 拓扑 | 暂存、总线传输和同步 |
| 设备到主机（D2H） | 计算是否已写完源块 | 等依赖、复制、写入后端 |
| 设备到设备 | 两端能否直达、实际链路与方向 | 例如经 PCIe 或 NVLink 的传输与完成通知 |

在 CUDA 路径中，可分页内存参与传输时可能经过临时固定缓冲。固定内存（pinned memory）能让设备直接访问稳定的主机页，但占用的页无法随意换出。所谓“零拷贝”要指明省掉了哪段中转。省去一次主机内复制时，数据仍可能跨总线。平台说明见 [CUDA 内存与异步执行](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution)。

## 把容量换成时间

假设设备容量为 80 GiB，权重分片占 35 GiB，工作区、运行时与预留共 15 GiB，那么还剩 30 GiB。按[每个位置 512 KiB](./02-kv-cache-fundamentals.md)且所有层都在这张卡上计算，忽略对齐时能容纳 61,440 个位置。这里是给定预算的算术示例，实际可用量应从引擎初始化记录核对。

若要读回其中 128 个位置，数据量就是 64 MiB。假设这段路径的有效带宽为 16 GiB/s，仅搬运这些字节就要约 3.9 ms。比较两条路径时，要固定数据量、方向、并发和传输端点。链路的峰值与双向总带宽不能直接代替一次读取的有效带宽。

## 异步提交能省下多少等待

主线程提交后可以继续安排不依赖这份数据的工作。提交返回只说明工作已排入执行流。下面假设两层有独立目标缓冲，复制和计算确实可以并行。每次复制用两个时隙，每层计算用一个时隙。

{{< timeline >}}
title: "相同的两层，串行六格与重叠五格"
unit: "时隙"
ticks: [0, 1, 2, 3, 4, 5, 6]
tracks:
  - name: "串行"
    bars: [[0, 2, "读 0"], [2, 3, "算 0"], [3, 5, "读 1"], [5, 6, "算 1"]]
  - name: "复制流"
    bars: [[0, 2, "读 0"], [2, 4, "读 1"]]
  - name: "计算流"
    bars: [[2, 3, "算 0"], [4, 5, "算 1"]]
steps:
  - at: 0
    title: "提交读取"
    detail: "计算还没有输入。此时提前消费目标缓冲会读到未完成的数据。"
  - at: 2
    title: "第一层可用"
    detail: "算第 0 层的同时，复制流把第 1 层的数据放进另一块缓冲。"
  - at: 3
    title: "等一个时隙"
    detail: "计算已经追上复制。第 1 层还差一格才可用。"
  - at: 5
    title: "重叠路径先结束"
    detail: "两次复制都要做，但第 1 层读取的前半段与第 0 层计算重叠了。"
  - at: 6
    title: "串行路径结束"
    detail: "两条路径做相同的工作。首层先读、末层再算，这两段不会消失。"
{{< /timeline >}}

### 用 CUDA 事件标出可读点

下面的 PyTorch 示例使用两个固定内存张量模拟逐层输入。预先分配设备目标，先提交两次复制，再让计算流分别等各自的事件。主机保留输入和输出，直到最后一次计算完成。运行需要可用的 CUDA 设备。

```python
import torch

host = [torch.full((1024,), x, pin_memory=True) for x in (1.0, 2.0)]
device = [torch.empty_like(x, device="cuda") for x in host]
copies = torch.cuda.Stream()
copies.wait_stream(torch.cuda.current_stream())
ready = []
with torch.cuda.stream(copies):
    for src, dst in zip(host, device):
        dst.copy_(src, non_blocking=True)
        ready.append(copies.record_event())

results = []
for dst, event in zip(device, ready):
    torch.cuda.current_stream().wait_event(event)
    results.append(dst.sum())
print(torch.stack(results).cpu().tolist())  # [1024.0, 2048.0]
```

这个小例验证的是依赖关系。数据很小，不能用它证明发生了图中的时间重叠。要验证重叠，需要在设备时间线上看到第二次复制与第一次计算的执行区间相交。若改为在第一次计算前等整个复制流，便会连第二次复制一起等完。

## 对照 UCM 的配置与实现

`store_pipeline` 由 [v0.9.1 的注册表](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/store/pipeline/connector.py#L413-L429) 按完整名称查找。下面的拼写可直接在该表中找到。

- `Cache|Posix` 可使用本地文件目录。若换成共享挂载，组合名不变，但还要验证两台机器是否访问同一份数据。
- `Cache|Ds3fs` 是另一个注册名。后端库、连接参数和访问权限仍要另外配置。

批提交也有类似的区别。传入 A、B、C、D 四份地址描述可以减少调用次数，但四块数据仍有各自的地址，字节数不会因此减少。下一步可看[共享缓冲如何决定谁发起下层读](../02-storage/04-cache-backend.md)和[复制前后的两个依赖](../05-shared-infrastructure/01-transport-layer.md)。
