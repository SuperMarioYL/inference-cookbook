---
title: "混合精度训练"
description: "比较 FP16 和 BF16 的指数与尾数，跟踪一次缩放、反缩放和溢出跳步。"
weight: 12
---

混合精度有两项独立的决定。autocast 依据设备和算子选择计算类型。GradScaler 改变梯度的数值尺度，帮助降低小梯度转成零的风险。

## 1. 为什么需要混合精度

### 1.1 FP32 vs FP16 对比

| 特性 | FP32 (float) | FP16 (half) | BFloat16 |
|------|--------------|-------------|----------|
| **精度** | ~7 位十进制 | ~3 位十进制 | ~2 位十进制 |
| **数值范围** | ±3.4×10³⁸ | ±65504 | ±3.4×10³⁸ |
| **内存占用** | 4 字节 | 2 字节 | 2 字节 |
| **典型用途** | 参数与高精度累加 | 支持的低精度算子 | 支持的低精度算子 |

一个 FP16 元素占用的空间是 FP32 的一半。训练还要保存参数、梯度和优化器状态，所以总显存节省比例与速度变化都要实际测量。

### 1.2 混合精度训练架构

| 阶段 | 本例的精度 | 数值尺度 |
| --- | --- | --- |
| 持久参数 | FP32 | 原始权重 |
| autocast 的矩阵乘 | 可使用 FP16 | 按算子规则转换输入 |
| 计算损失并缩放 | 此例损失为 FP32 | 乘当前 scale |
| 反向后叶参数的梯度 | 对应 FP32 参数 | 仍为放大后的梯度 |
| unscale 后 | 仍为 FP32 | 除以当前 scale，才可按原值裁剪 |

## 2. Autocast 机制

### 2.1 核心 API

```python
import torch
from torch.amp import autocast, GradScaler

model = torch.nn.Linear(4, 2).cuda()
dataloader = [(torch.randn(8, 4, device="cuda"), torch.arange(8, device="cuda") % 2)]
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters())
scaler = GradScaler("cuda")

for data, target in dataloader:
    optimizer.zero_grad()

    # 前向传播在 autocast 上下文中
    with autocast(device_type="cuda"):
        output = model(data)
        loss = criterion(output, target)

    # 反向传播使用梯度缩放
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

CPU 下可以用 BF16 验证 autocast 的公开入口。这里对矩阵乘启用 autocast，网络参数和原始输入可以保持 FP32。BF16 的指数范围接近 FP32，通常无需做 FP16 训练所用的梯度缩放。[2.15 AMP](https://docs.pytorch.org/docs/2.15/amp.html)

```python
import torch

x = torch.ones(4, 4)
with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
    y = x @ x
assert y.dtype == torch.bfloat16
torch.testing.assert_close(y.float(), torch.full((4, 4), 4.0))
```

### 2.2 Autocast 类型提升规则

| CUDA 上以 FP16 为目标的例子 | 策略 |
| --- | --- |
| 符合条件的 linear、mm | 可使用低精度执行 |
| 符合条件的 softmax、layer_norm | 按 FP32 策略执行 |
| 符合提升规则的多输入操作 | 按输入类型共同决定 |
| 不在策略表上的操作 | 按其本身的输入与规则执行 |

上表只说明几类策略。CPU、CUDA 的适用列表和目标类型不同。详见 [AMP 算子参考](https://docs.pytorch.org/docs/2.15/amp.html#autocast-op-reference)。

**典型算子分类**：

| 类别 | 算子示例 | 精度选择 | Rationale |
|------|----------|----------|-----------|
| **FP16 算子** | `matmul`、`conv2d`、`linear` | FP16 | 计算密集，FP16 加速明显 |
| **FP32 算子** | `softmax`、`log_softmax`、`cross_entropy`、`layer_norm` | FP32 | 数值敏感，需要高精度 |
| **提升算子** | `addcdiv`、`dot`、`grid_sample` | 取最高精度 | 不做类型转换，保持输入类型 |

源码位置：`torch/amp/autocast_mode.py`

### 2.3 Autocast 工作原理

```python
import torch

x_fp32 = torch.randn(1000, 1000, device='cuda')  # FP32

with torch.autocast(device_type='cuda'):
    # torch.mm 在 autocast 列表中 -> 自动转 FP16
    y = x_fp32 @ x_fp32  # 输入 FP32，自动转为 FP16 计算
    print(y.dtype)  # torch.float16

    # softmax 需要 FP32 精度 -> 保持 FP32
    z = torch.softmax(y, dim=-1)  # 自动转回 FP32 计算
    print(z.dtype)  # torch.float32
```

**实现机制**：
- Autocast 通过**线程局部状态**（TLS）控制是否启用
- 进入 `with autocast(device_type="cuda"):` 时设置 TLS 标志
- 每个算子在分发前检查 TLS，决定是否转换类型
- 退出上下文后恢复原始状态

源码位置：`aten/src/ATen/autocast_mode.cpp`（C++ 实现）

## 3. GradScaler - 梯度缩放器

### 3.1 为什么需要梯度缩放

FP16 的数值范围很小（±65504），容易出现**梯度下溢**（gradient underflow）：

```python
# 小梯度在 FP16 中会变成 0
grad_fp32 = 1e-8  # FP32 可以表示
grad_fp16 = torch.tensor(grad_fp32, dtype=torch.float16)
print(grad_fp16)  # 0.0（下溢！）
```

**解决方案**：在 `loss.backward()` 前将 loss 乘以缩放因子（scale），梯度也会被同比例放大：

```mermaid
flowchart TD
    A["损失乘 scale · 示例取 8"] --> B["反向传播"]
    B --> C["反缩放并检查梯度"]
    C --> D{"梯度有限？"}
    D -->|"是"| E["按需裁剪并更新权重"]
    D -->|"否"| F["跳过本次更新"]
    E --> G["更新缩放因子"]
    F --> G
```

### 3.2 GradScaler API

```python
from torch.amp import GradScaler

scaler = GradScaler(
    "cuda",
    init_scale=2.**16,  # 初始缩放因子
    growth_factor=2.0,  # 增长因子
    backoff_factor=0.5, # 回退因子
    growth_interval=2000,  # 每 N 次迭代尝试增大 scale
)

for data, target in dataloader:
    optimizer.zero_grad()

    with autocast(device_type="cuda"):
        output = model(data)
        loss = criterion(output, target)

    # 1. 缩放 loss
    scaler.scale(loss).backward()

    # 2. unscale 梯度（检查 NaN/Inf）
    scaler.unscale_(optimizer)

    # 3. 梯度裁剪（可选，必须在 unscale 后）
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # 4. 更新参数（如果梯度有效）
    scaler.step(optimizer)

    # 5. 更新 scaler 的缩放因子
    scaler.update()
```

### 3.3 动态缩放因子调整
为了在三个步骤里看见增减，图中单独设置 `init_scale=8, growth_interval=2`。前面的代码示例使用初值 65536 和间隔 2000。
{{< stateboard >}}
title: "GradScaler 如何跳过溢出的更新"
rows: ["scale", "有限步数", "优化器"]
steps:
  - title: "设定示例参数"
    detail: "为便于观察，初值 8，growth_interval=2，growth_factor=2，backoff_factor=0.5。"
    cells: [["8"], ["0"], ["待运行"]]
    focus: [[0, 0]]
  - title: "第一步梯度有限"
    detail: "step 更新权重，update 记录一次成功，尚未达到增长间隔。"
    cells: [["8"], ["1"], ["已更新"]]
    focus: [[1, 0], [2, 0]]
  - title: "第二步梯度有限"
    detail: "再成功一次后 scale 从 8 增到 16，计数清零。"
    cells: [["16"], ["0"], ["已更新"]]
    focus: [[0, 0], [1, 0]]
  - title: "第三步出现 Inf"
    detail: "该优化器本步跳过参数更新，update 把 scale 从 16 降回 8。"
    cells: [["8"], ["0"], ["跳过"]]
    focus: [[0, 0], [2, 0]]
{{< /stateboard >}}

按图中设置，连续两次有限梯度令缩放从 8 变为 16。下一次溢出会跳过参数更新并把缩放减半。实际值由 [GradScaler 配置](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/amp/grad_scaler.py) 决定。

## 4. 代码路径调试

### 4.1 Autocast 启用流程

```python
# 用户代码
with torch.autocast(device_type='cuda'):
    y = x @ x.T
```

**执行链路**：
1. `torch.autocast.__enter__()` → 设置 C++ 侧 TLS 状态
2. `torch.set_autocast_enabled("cuda", True)`
3. 执行 `x @ x.T`：
   - 分发到 `at::mm` 算子
   - 检查 `at::autocast::is_autocast_enabled()` → True
   - 查询算子白名单 → `mm` 在 FP16 列表中
   - 自动转换：`x.to(torch.float16)` 和 `x.T.to(torch.float16)`
   - 调用 FP16 版本的 `at::mm`
4. 返回 FP16 Tensor
5. `torch.autocast.__exit__()` → 恢复 TLS 状态

源码位置：
- Python: `torch/amp/autocast_mode.py`
- C++: `aten/src/ATen/autocast_mode.cpp`

### 4.2 GradScaler 的两次状态更新

`scaler.step(optimizer)` 先确保梯度已 unscale，然后根据本轮检查结果决定是否调用优化器。若需要梯度裁剪，应在 `scaler.unscale_(optimizer)` 之后、`step` 之前进行。`scaler.update()` 在这一步或本轮各优化器完成之后更新缩放因子；这解释了为什么训练循环要依序调用两个方法。混合精度推理没有反向传播，无需调用 GradScaler。[GradScaler 源码](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/amp/grad_scaler.py)

## 5. BFloat16 vs Float16

### 5.1 格式对比

{{< mechanism "torch-float-bits" >}}

**优势对比**：
- **Float16**：精度更高（10位尾数），但易溢出（5位指数）
- **BFloat16**：范围更大（8位指数），不易溢出，但精度较低（7位尾数）

### 5.2 使用场景

```python
# CUDA（Ampere 架构及更新）- 优先使用 BFloat16
with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    output = model(input)

# CPU 示例选用 BF16
with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
    output = model(input)

# 旧 GPU（Pascal, Volta）- 只能用 Float16
with torch.autocast(device_type='cuda', dtype=torch.float16):
    output = model(input)
```

## 6. 实战示例

### 6.1 完整训练循环

```python
import torch
from torch.amp import autocast, GradScaler

torch.manual_seed(0)
model = torch.nn.Linear(16, 4).cuda()
num_epochs = 2
dataloader = [(torch.randn(8, 16), torch.arange(8) % 4)]
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scaler = GradScaler("cuda")

for epoch in range(num_epochs):
    for batch in dataloader:
        data, target = batch
        data, target = data.cuda(), target.cuda()

        optimizer.zero_grad()

        # 前向传播 - 自动混合精度
        with autocast(device_type="cuda"):
            output = model(data)
            loss = criterion(output, target)

        # 反向传播 - 梯度缩放
        scaler.scale(loss).backward()

        # 梯度裁剪（可选）
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 优化器更新
        scaler.step(optimizer)
        scaler.update()
```

### 6.2 性能对比

独立比较同一张卡上的两条前向路径。先核对输出，再分别预热并报告事件时间。

```python
import torch

model = torch.nn.Linear(512, 512).eval().cuda()
x = torch.randn(128, 512, device="cuda")

@torch.no_grad()
def bench(amp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for _ in range(10):
            y = model(x)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            y = model(x)
        end.record()
        end.synchronize()
    return y.float(), start.elapsed_time(end) / 100

base, fp32_ms = bench(False)
actual, amp_ms = bench(True)
torch.testing.assert_close(actual, base, rtol=0.01, atol=0.005)
print("FP32 ms", fp32_ms, "AMP ms", amp_ms)
```

## 7. 常见问题

### 7.1 Loss 变成 NaN

**原因**：梯度上溢或下溢。

**解决方案**：
1. 检查初始 scale 是否过大/过小
2. 检查 learning rate 是否过大
3. 使用梯度裁剪

### 7.2 Autocast 覆盖范围

**错误示例**：
```python
# 错误：backward 在 autocast 内
with autocast(device_type="cuda"):
    output = model(data)
    loss = criterion(output, target)
    loss.backward()  # 不推荐！
```

**正确示例**：
```python
# 正确：只包裹前向传播
with autocast(device_type="cuda"):
    output = model(data)
    loss = criterion(output, target)

loss.backward()  # 在 autocast 外
```

### 7.3 自定义算子的 Autocast 支持

```python
# 方法 1 - 使用 custom_fwd/custom_bwd
from torch.amp import custom_fwd, custom_bwd

class MyFunction(torch.autograd.Function):
    @staticmethod
    @custom_fwd(device_type="cuda")
    def forward(ctx, x):
        # Autocast 会自动应用类型转换
        return x * 2

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        return grad_output * 2

# 方法 2 - 手动控制
class MyOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # 强制使用 FP32
        with torch.autocast(device_type='cuda', enabled=False):
            return x.float() * 2
```

## 8. 小结

| 核心机制 | 关键点 |
|----------|--------|
| **Autocast** | 自动选择算子精度（FP16/FP32），无需手动转换 |
| **GradScaler** | 动态梯度缩放，防止 FP16 下溢/上溢 |
| **FP16 vs BF16** | FP16 精度高但易溢出，BF16 范围大更稳定 |
| **性能提升** | 1.5-3x 加速（取决于模型和硬件） |
| **内存节省** | 约 50%（激活值和梯度减半） |
| **适用场景** | 几乎所有训练任务（需 GPU 支持 Tensor Core） |

## 9. 延伸阅读

- [上一篇 - CUDA Stream 与 Event](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-streams)
- [下一篇 - 内存优化实战](/pytorch/05-advanced-topics/11-cuda-memory-tutorial/) - 结合 AMP 的显存优化
- [NVIDIA AMP 文档](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/)
- PyTorch 源码：`torch/amp/autocast_mode.py`、`torch/amp/grad_scaler.py`
