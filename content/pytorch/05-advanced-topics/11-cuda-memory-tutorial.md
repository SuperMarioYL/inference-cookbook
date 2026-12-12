---
title: "CUDA 内存管理教程"
description: "同一设备与流上记录 CUDA 分配量和保留量，解释删除张量与归还显存的区别。"
weight: 11
---

删除最后一个张量引用之后，显存监控可能仍显示有占用。先用两套数字区分原因。

## 1. 为什么需要 CUDA 内存管理

`memory_allocated()` 跟踪张量当前占用的字节，`memory_reserved()` 跟踪缓存分配器管理的总量。后者包括可以留给下一次请求的空间。两者都与整进程的设备占用有区别。

## 2. 核心概念

### 2.1 设备内存 vs 主机内存

```mermaid
flowchart TD
    A["x_cpu · 主机张量"] -->|"复制到 CUDA"| B["x_gpu · 设备张量"]
    B -->|"复制回 CPU"| C["y_cpu · 新主机张量"]
```

`torch.device` 表示目标设备。上图跨设备复制后，两侧各有自己的存储。

**关键特性对比**：

| 特性 | CPU 内存 | GPU 显存 |
|------|----------|----------|
| **容量** | 通常 16GB-256GB | 通常 8GB-80GB（受限） |
| **访问速度** | 较慢（DDR4/DDR5） | 极快（HBM/GDDR6） |
| **分配开销** | 较小（glibc malloc） | 较大（cudaMalloc ~1ms） |
| **并行计算** | 多线程（数十核） | 大规模并行（数千核） |
| **PyTorch 设备标识** | `torch.device('cpu')` | `torch.device('cuda:N')` |

### 2.2 显式设备放置

创建 Tensor 时可以指定设备：

```python
import torch

# 方法 1 - 创建时指定
x_cpu = torch.randn(3, 4, device='cpu')
x_gpu = torch.randn(3, 4, device='cuda:0')  # 放置在第 0 号 GPU

# 方法 2 - 先创建后迁移
x = torch.randn(3, 4)  # 默认在 CPU
x = x.to('cuda')       # 迁移到当前默认 GPU
x = x.cuda(0)          # 迁移到 GPU 0（旧式 API）

# 查询 Tensor 所在设备
print(x.device)       # cuda:0
print(x.is_cuda)      # True
```

**关键规则**：
- 同一运算的所有输入 Tensor 必须在同一设备上
- 跨设备运算会抛出 `RuntimeError: Expected all tensors to be on the same device`

### 2.3 数据传输 - CPU ↔ GPU

```python
# CPU -> GPU（分配显存 + 拷贝数据）
x_cpu = torch.randn(1000, 1000, device='cpu')
x_gpu = x_cpu.to('cuda')  # 同步拷贝，阻塞 CPU

# GPU -> CPU（拷贝回主机内存）
y_cpu = x_gpu.to('cpu')

# GPU 0 -> GPU 1（跨 GPU 拷贝）
x_gpu0 = torch.randn(100, device='cuda:0')
x_gpu1 = x_gpu0.to('cuda:1')
```

**性能提示**：
- `to()` 方法会自动检测目标设备，如果已在目标设备则返回原 Tensor（避免不必要拷贝）
- 数据传输受 PCIe 带宽限制（通常 16GB/s），大 Tensor 传输会成为瓶颈

## 3. 显存分配与释放

### 3.1 延迟分配机制

PyTorch 采用**惰性初始化**：只有在第一次操作 CUDA Tensor 时才会初始化 CUDA 上下文和分配显存。

```python
import torch

# 此时还未分配显存
x = torch.randn(1000, 1000, device='cuda')

# 现在才真正分配显存并执行运算
y = x + 1

# 查看当前显存使用
print(f"已分配：{torch.cuda.memory_allocated() / 1e6:.2f} MB")
print(f"已缓存：{torch.cuda.memory_reserved() / 1e6:.2f} MB")
```

### 3.2 缓存分配器工作原理

为避免频繁调用耗时的 `cudaMalloc`/`cudaFree`，PyTorch 使用 **CachingAllocator** 维护显存池：

{{< stateboard >}}
title: "同一设备块怎样被下一次分配复用"
rows: ["操作", "allocated", "reserved", "缓存块甲"]
steps:
  - title: "申请 x"
    detail: "在默认缓存分配器下，假设开始没有可复用的合适块。"
    cells: [["分配 x"], ["增加"], ["增加"], ["在用"]]
    focus: [[1, 0], [2, 0]]
  - title: "释放最后引用"
    detail: "同一流上的工作满足复用条件后，块可留在分配器中。"
    cells: [["删除 x"], ["下降"], ["可不变"], ["空闲"]]
    focus: [[1, 0], [3, 0]]
  - title: "申请相同尺寸"
    detail: "若选中同一个块，就不必再向设备申请新空间。"
    cells: [["分配 y"], ["增加"], ["可不变"], ["在用"]]
    focus: [[3, 0]]
  - title: "删除后清空可释放缓存"
    detail: "只有未被使用且可归还的区域才会交还设备。"
    cells: [["清缓存"], ["已下降"], ["可能下降"], ["可归还"]]
    focus: [[2, 0]]
{{< /stateboard >}}

**关键特性**：
- **内存池复用**：删除 Tensor 后，显存不立即归还系统，而是放入缓存池供后续分配复用
- **减少系统调用**：已释放且满足复用条件的缓存块可以用于同类请求，减少 `cudaMalloc` 调用
- **碎片化管理**：自动分割和合并内存块

### 3.3 手动释放显存

在单独进程中运行。使用同一个设备和默认流，确保 x 和 y 没有其他引用。同步只为了分清观测时点。

```python
import torch

def report(label):
    torch.cuda.synchronize()
    print(label, torch.cuda.memory_allocated(), torch.cuda.memory_reserved())

report("start")
x = torch.empty(1024, 1024, device="cuda", dtype=torch.float32)
report("x")
del x
report("del x")
y = torch.empty(1024, 1024, device="cuda", dtype=torch.float32)
report("y")
del y
torch.cuda.empty_cache()
report("empty_cache")
```

张量的逻辑数据量为 4 MiB。保留量的增长可能按更大的块进行。可对照 [CUDA 内存说明](https://docs.pytorch.org/docs/2.15/notes/cuda.html#memory-management)。

**注意**：
- `torch.cuda.empty_cache()` 只释放**未被占用**的缓存，不会删除仍有引用的 Tensor
- 频繁调用 `empty_cache()` 会导致性能下降（失去缓存优势）

## 4. 显存使用监控

### 4.1 基础统计 API

```python
import torch

# 已分配显存（实际被 Tensor 占用的）
allocated = torch.cuda.memory_allocated(device=0)
print(f"已分配：{allocated / 1e9:.2f} GB")

# 已缓存显存（包括空闲的缓存）
reserved = torch.cuda.memory_reserved(device=0)
print(f"已缓存：{reserved / 1e9:.2f} GB")

# GPU 总显存容量
total = torch.cuda.get_device_properties(0).total_memory
print(f"总容量：{total / 1e9:.2f} GB")
```

### 4.2 详细内存快照

```python
# 获取详细的内存统计信息
stats = torch.cuda.memory_stats(device=0)

print(f"峰值已分配：{stats['allocated_bytes.all.peak'] / 1e9:.2f} GB")
print(f"峰值已缓存：{stats['reserved_bytes.all.peak'] / 1e9:.2f} GB")
print(f"活跃分配次数：{stats['num_alloc_retries']}")

# 生成人类可读的摘要
print(torch.cuda.memory_summary(device=0))
```

### 4.3 内存分析器（高级）

```python
# PyTorch 2.1+ 提供的内存分析工具
torch.cuda.memory._record_memory_history()

# ... 执行你的代码 ...

# 生成内存快照（可用 Chrome 查看）
torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")

torch.cuda.memory._record_memory_history(enabled=None)  # 停止记录
```

## 5. 多 GPU 管理

### 5.1 设备选择与切换

```python
import torch

# 查询可用 GPU 数量
num_gpus = torch.cuda.device_count()
print(f"可用 GPU 数量：{num_gpus}")

# 获取当前默认设备
current_device = torch.cuda.current_device()
print(f"当前设备：{current_device}")

# 上下文管理器切换设备
with torch.cuda.device(1):
    # 在此上下文中，默认设备是 cuda:1
    x = torch.randn(100, device='cuda')  # 实际在 cuda:1
    print(x.device)  # cuda:1
```

### 5.2 显式设备放置（多 GPU 场景）

```python
# 在不同 GPU 上创建 Tensor
x_gpu0 = torch.randn(1000, device='cuda:0')
x_gpu1 = torch.randn(1000, device='cuda:1')

# 跨 GPU 计算（需先同步到同一设备）
# 错误示例：
# y = x_gpu0 + x_gpu1  # RuntimeError!

# 正确示例：
x_gpu1_on_gpu0 = x_gpu1.to('cuda:0')
y = x_gpu0 + x_gpu1_on_gpu0  # 在 cuda:0 上计算
```

## 6. 常见问题与解决方案

### 6.1 Out of Memory (OOM) 错误

先用尺寸估算请求，没必要真的申请一块可能耗尽整卡的张量。下例不分配设备内存。

```python
rows, cols, itemsize = 100_000, 100_000, 4
requested = rows * cols * itemsize
print(round(requested / 2**30, 2), "GiB")  # 37.25 GiB
```

如果峰值主要来自输入或激活，可先缩小 batch，再比较检查点重算或混合精度。清空缓存无法释放仍被张量使用的内存。

### 6.2 显存泄漏排查

首次反向会新建梯度，首次优化器更新可能分配动量。先让初始化完成，在相同输入形状和每轮的同一阶段记录占用，避免把一次性的增长误判为泄漏。

```python
import torch

model = torch.nn.Linear(16, 4).cuda()
opt = torch.optim.AdamW(model.parameters())
data = torch.ones(8, 16, device="cuda")
for step in range(6):
    opt.zero_grad(set_to_none=True)
    loss = model(data).square().mean()
    loss.backward()
    opt.step()
    del loss
    print(step, torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
```

如果活跃占用持续增加，排查是否有列表保留 GPU 输出或带历史的损失。只需要数值日志时保存 `loss.item()`，注意从设备取标量会引入同步。

### 6.3 同步与异步操作

主机提交调用之后，GPU 可以继续执行。要测一段设备工作，在同一个流记录开始和结束事件，并在读取时间前等待结束事件。下面只测热态矩阵乘。

```python
import torch

x = torch.randn(512, 512, device="cuda")
for _ in range(5):
    y = x @ x.T
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(20):
    y = x @ x.T
end.record()
end.synchronize()
print(start.elapsed_time(end) / 20, "ms")
```

## 7. 实战示例 - 优化数据加载

下面只接收单个固定页内存中的 CPU 张量。生产流负责异步拷贝，当前流消费设备张量。`wait_stream` 决定数据何时可以读取，`record_stream` 告诉缓存分配器该张量还会在另一条流上使用。两者负责不同的问题。[CUDA 流与分配器](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-streams)

```python
import torch

def prefetch(batches):
    copy_stream = torch.cuda.Stream()
    consumer = torch.cuda.current_stream()
    current = None
    for batch in batches:
        with torch.cuda.stream(copy_stream):
            upcoming = batch.to("cuda", non_blocking=True)
        if current is not None:
            yield current
        consumer.wait_stream(copy_stream)
        upcoming.record_stream(consumer)
        current = upcoming
    if current is not None:
        yield current

batches = [torch.full((8, 16), i, pin_memory=True) for i in range(3)]
sums = [x.sum() for x in prefetch(batches)]
assert torch.stack(sums).tolist() == [0, 128, 256]
assert list(prefetch([])) == []
```

本例保持 CPU 输入有效，且在默认消费流上使用所有输出。拷贝是否被计算覆盖，要从对应 GPU 的时间线判断。

## 8. 小结

| 概念 | 关键点 |
|------|--------|
| **设备放置** | 通过 `device` 参数或 `.to()` 方法指定 Tensor 位置 |
| **缓存分配器** | 复用显存避免频繁 cudaMalloc，通过 `empty_cache()` 手动释放 |
| **显存监控** | `memory_allocated()`（实际占用）vs `memory_reserved()`（含缓存） |
| **异步执行** | CUDA 操作异步提交，需 `synchronize()` 强制同步 |
| **跨设备操作** | 同一运算的所有 Tensor 必须在同一设备 |
| **OOM 处理** | 减小 batch size、使用 AMP、梯度检查点 |

## 9. 延伸阅读

- [Module 1 - Tensor/Storage](/pytorch/01-introduction/01-tensor-basics-tutorial/) - 理解 TensorImpl 和内存分配基础
- [下一篇 - 缓存分配器深入解析](https://docs.pytorch.org/docs/2.15/notes/cuda.html#memory-management) - CachingAllocator 源码剖析
- [CUDA Stream 与 Event](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-streams) - 异步执行与同步机制
- [PyTorch CUDA 官方文档](https://pytorch.org/docs/stable/notes/cuda.html)
