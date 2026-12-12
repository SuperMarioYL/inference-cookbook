---
title: "执行流程概览"
description: "用一个标量权重验证反向传播、清零与更新顺序，再区分 eager、图捕获和编译复用。"
weight: 4
---

训练一步会改变什么？先取只有一个权重的模型，令损失等于权重的平方。用 CPU 跑一次，不加动量与权重衰减，学习率为 0.1。

## 1. Eager Mode 端到端执行流程

Eager 模式下，Python 执行到张量操作时就发起相应计算。下面的四个断言分别检查清零、前向、反向、更新。

```python
import torch

w = torch.nn.Parameter(torch.tensor(2.0))
optimizer = torch.optim.SGD([w], lr=0.1)
optimizer.zero_grad(set_to_none=True)
assert w.grad is None
loss = w.square()
assert loss.item() == 4 and w.grad_fn is None
loss.backward()
assert w.grad.item() == 4 and w.item() == 2
optimizer.step()
torch.testing.assert_close(w, torch.tensor(1.6))
print(round(w.item(), 2), loss.item(), w.grad.item())  # 1.6 4.0 4.0
```

此时变量 `loss` 仍是更新前算出的 4。再次执行 `w.square()` 才得到约 2.56。若把 `zero_grad` 移到 `backward` 和 `step` 中间，这一步的梯度就丢了。多个微批共用一次更新时，在第一份微批之前清零，全部反向完成后才更新。[SGD 调用示例](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html)

### 1.1 张量创建 - `torch.randn()` 的完整路径

从固定标量换到一批输入，`torch.randn(2, 3, dtype=torch.float32)` 请求六个数。工厂函数先取得逻辑容量 24 字节的空张量，再由 `normal_` 写入正态样本。沿 [Tensor 创建路径](/pytorch/02-fundamentals/04-tensor-creation-codepath/) 可以分别观察分配器和随机填充。

### 1.2 前向传播 - `model(x)` 的调用链

模型通常把计算封装在 `nn.Module.forward` 里。调用 `model(x)` 时，模块会安排已有的前后置 hook。以一个需要求导的 CPU 矩阵乘为例，分发器把求导包装和设备计算接起来。

{{< trace >}}
title: "一次前向如何产生带历史的输出"
actors: ["调用方", "模块", "求导包装", "CPU 实现"]
steps:
  - {from: 0, to: 1, label: "model(x)", detail: "先执行已注册的前置 hook，再进入 forward。"}
  - {from: 1, to: 2, label: "mm(x, w)", detail: "分发器根据算子、输入和线程状态选择实现。此处开启了梯度记录。"}
  - {from: 2, to: 3, label: "重新分发", detail: "包装层让下层实现计算矩阵乘，避免再次进入自己。"}
  - {from: 3, to: 2, label: "返回结果", detail: "设备实现给出前向张量。"}
  - {from: 2, to: 1, label: "关联反向节点", detail: "记录后续反向需要的输入及张量关系。"}
  - {from: 1, to: 0, label: "交回输出", detail: "已有的后置 hook 有机会替换返回值。"}
{{< /trace >}}

图省略了绑定层。对照 [模块调用](/pytorch/03-core-modules/02-module-hooks-system/) 和 [分发器](/pytorch/03-core-modules/07-dispatcher-core/) 可以找到两处独立的控制点。

### 1.3 反向传播 - `loss.backward()` 的执行过程

回到标量例子，`loss.backward()` 从 1 开始沿计算图反传。平方的导数是 2w，因此 w=2 时，累加到 `w.grad` 的值为 4。反向执行器负责在依赖满足时安排各节点。

```mermaid
flowchart TD
    L["标量损失 · 种子 1"] --> S["平方的反向计算"]
    S -->|"1 × 2w = 4"| A["AccumulateGrad"]
    A --> W["写入 w.grad"]
```

在叶张量上读取 `w.grad_fn` 得到 `None`。从 `loss.grad_fn.next_functions` 顺着边才会找到给叶张量累加梯度的节点。若同一变量用在两条分支，先看[两个贡献怎样合并](/pytorch/02-fundamentals/06-engine-execution/)。

### 1.4 参数更新 - `optimizer.step()` 的流程

`optimizer.step()` 读取参数的 `.grad`。本例执行 `2 − 0.1 × 4 = 1.6`。带动量或 Adam 的更新还会读写优化器状态。[优化器教程](/pytorch/01-introduction/04-optimizer-tutorial/) 展示了各步骤留下的值。

---

## 2. torch.compile 执行流程

`torch.compile` 是 PyTorch 2.0 引入的编译模式，通过 **TorchDynamo + AOTAutograd + Inductor** 三级流水线将 Python 代码转换为优化后的机器码。

### 2.1 编译触发 - Dynamo 拦截帧执行

```python
model = torch.compile(model)  # 包装模型
output = model(x)              # 首次调用触发编译
```

当 `torch.compile(model)` 被调用时：

1. **包装阶段**：`torch._dynamo.eval_frame.optimize()`（`torch/_dynamo/eval_frame.py` 第 1463 行）返回一个 `OptimizeContext` 上下文管理器。它通过 `set_eval_frame()` 注册一个自定义的 **CPython 帧求值函数**（通过 C 扩展 `torch/_C/_dynamo/eval_frame` 实现）。

2. **帧拦截**：当 Python 执行到被编译的函数时，CPython 的帧求值机制被拦截。TorchDynamo 获得当前帧的字节码（bytecode），开始进行符号化追踪。

3. **符号执行**：`InstructionTranslator`（`torch/_dynamo/symbolic_convert.py`）逐条解释 Python 字节码，将 PyTorch 操作记录到一个 `OutputGraph`（`torch/_dynamo/output_graph.py`）中，生成 **FX Graph**。

4. **Graph Break**：当遇到无法符号化追踪的操作（如数据依赖的控制流、不支持的 Python 特性），Dynamo 会执行 **graph break** —— 将已收集的部分编译为一个子图，剩余部分回退到 Eager 模式执行。

### 2.2 AOTAutograd - 前向/反向图分离

FX Graph 生成后，进入 AOTAutograd 阶段（`torch/_functorch/aot_autograd.py`）：

1. **功能化（Functionalization）**：将所有 in-place 操作和 view 操作转化为 out-of-place 的函数式操作，消除 aliasing。

2. **联合追踪**：使用 `make_fx` 同时追踪前向计算和反向计算，生成一个联合图。

3. **前向/反向分割**：通过 `min-cut partitioning` 算法，将联合图分割为独立的 **前向图** 和 **反向图**。分割点的选择旨在最小化前向图需要保存（saved for backward）的中间张量数量。

4. **分别编译**：前向图和反向图各自作为独立的 FX Graph 被传递给下游后端（默认是 Inductor）。

### 2.3 Inductor 后端 - 代码生成

Inductor（`torch/_inductor/compile_fx.py`）是 `torch.compile` 的默认后端编译器：

1. **图降级**：将 ATen 级别的操作降级为更底层的原语（prims），便于融合优化。

2. **融合（Fusion）决策**：分析数据依赖关系，决定哪些操作可以融合到同一个 kernel 中执行。关键策略包括：
   - Pointwise 操作融合（element-wise 操作链合并为单个 kernel）。
   - Reduction 操作的内外循环优化。
   - 调度策略选择（`torch/_inductor/scheduler.py`）。

3. **代码生成**：
   - **GPU**：生成 Triton kernel 代码（`torch/_inductor/codegen/triton.py`），Triton 是一种 Python-like 的 GPU 编程语言，由编译器自动处理 tiling、内存合并等优化。
   - **CPU**：生成 C++/OpenMP kernel 代码（`torch/_inductor/codegen/cpp.py`），利用向量化指令（AVX2/AVX-512）和多线程并行。

4. **编译与缓存**：生成物可按配置存入磁盘缓存。定位本次使用的文件时，以 `TORCH_LOGS="output_code"` 输出的实际路径为准。

```mermaid
flowchart TD
    F["执行包装后的 Python 函数"] --> D["Dynamo 捕获 FX 图"]
    D --> A{"需要求导吗？"}
    A -->|"训练示例"| T["AOTAutograd 处理前向与反向"]
    A -->|"仅推理"| I["处理前向图"]
    T --> G["Inductor 调度与生成代码"]
    I --> G
    G --> X["调用生成的内核或已有算子库"]
```

### 2.4 Guard 机制 - 编译有效性守卫

编译后的代码不是在所有情况下都有效的。Dynamo 会为每段编译代码生成一组 **Guards**（守卫条件），例如：

- 输入张量的 `dtype`、`device`、`requires_grad` 是否与编译时一致。
- 输入张量的 `shape` 是否匹配（或满足 dynamic shape 约束）。
- 闭包中捕获的 Python 变量值是否发生变化。
- 全局配置状态是否改变。

一次调用可以检查同一段代码已有的多个结果。某条目的条件不满足时，还会尝试其他候选。全部失配且允许继续编译时，才重新捕获。参见[长度从 4 变成 8 再回到 4](/pytorch/05-advanced-topics/06-guard-mechanism/)。

---

## 3. 训练循环状态机

前向可以逐算子执行，也可以调用已编译的模型。两种路径都需要先得到本轮损失，再用反向产生的梯度更新参数。

{{< stateboard >}}
title: "普通 SGD 的一次更新"
rows: ["执行阶段", "权重 w", "本次损失", "w.grad"]
steps:
  - title: "清旧梯度"
    detail: "本例每个 batch 更新一次。"
    cells: [["zero_grad"], ["2"], ["·"], ["None"]]
    focus: [[3, 0]]
  - title: "选择前向路径"
    detail: "选择 eager 或已编译的同一计算，得到相同的损失。"
    cells: [["前向"], ["2"], ["4"], ["None"]]
    focus: [[2, 0]]
  - title: "累加梯度"
    detail: "平方的导数为 2w，权重仍未改变。"
    cells: [["backward"], ["2"], ["4"], ["4"]]
    focus: [[3, 0]]
  - title: "使用梯度"
    detail: "读取 4 后更新权重，保留已有梯度直到下一轮清零。"
    cells: [["step"], ["1.6"], ["4"], ["4"]]
    focus: [[1, 0]]
{{< /stateboard >}}

---

## 4. Eager vs Compiled - 关键差异对比

### 4.1 执行粒度

Eager 按代码逐个发起操作。编译后，允许融合的运算可能合为一个内核，一张图也可能调用多个库函数。发生图中断时，程序还会回到 Python 继续执行。

### 4.2 Autograd 行为

| 维度 | Eager Mode | Compiled Mode |
|------|-----------|---------------|
| **计算图构建** | 运行时动态构建 | AOTAutograd 静态追踪 |
| **反向图** | 隐式存在于 grad_fn 链中 | 显式 FX Graph，可独立优化 |
| **中间值保存** | 由各 autograd::Node 决定 | min-cut 算法全局优化 |

### 4.3 性能特征

分别记录首次耗时与固定输入预热后的耗时，先确认输出与梯度一致。编译时间、图中断和重复编译都会影响收益，不能只凭生成了代码就推断提速。

### 4.4 关键源码文件对照

下表将两种模式下的关键流程映射到具体源码文件：

| 流程阶段 | Eager Mode | Compiled Mode |
|---------|-----------|---------------|
| **入口** | `Module.__call__` | `torch._dynamo.eval_frame.optimize` |
| **图表示** | 无显式图 | `torch.fx.Graph` |
| **算子执行** | `aten/src/ATen/core/dispatch/Dispatcher.h` | `torch/_inductor/codegen/` |
| **反向传播** | `torch/csrc/autograd/engine.h` | AOTAutograd 生成的反向图 |
| **优化策略** | 算子级优化（cuBLAS、cuDNN） | 图级融合 + 算子级优化 |

---

## 5. 执行流程中的核心数据结构

在整个执行流程中，有几个核心数据结构贯穿始终：

### 5.1 Tensor 与 TensorImpl

`torch.Tensor` 是 Python 层面的张量对象，底层持有一个 `c10::TensorImpl` 指针（`c10/core/TensorImpl.h`）。`TensorImpl` 包含：

- **Storage**：实际数据的内存持有者，包含 `data_ptr`、`allocator`、`size` 信息。
- **sizes / strides**：维度信息和内存布局。
- **AutogradMeta**：自动微分元信息，包含 `grad_fn`（指向计算图中的 Node）和 `grad`（累积梯度）。

### 5.2 FX Graph

`torch.fx.Graph`（`torch/fx/graph.py`）是编译模式下的核心 IR（中间表示）：

- 由 `Node` 组成的有向无环图，每个 Node 表示一个操作。
- Node 类型包括：`placeholder`（输入）、`call_function`（函数调用）、`call_method`（方法调用）、`output`（输出）。
- FX Graph 在 Dynamo、AOTAutograd、Inductor 三个阶段之间传递和变换。

### 5.3 Autograd Graph

Eager 模式下的计算图由 `autograd::Node`（`torch/csrc/autograd/function.h`）构成：

- 每个 Node 实现 `apply()` 方法，计算局部雅可比 - 向量积。
- Node 之间通过 `Edge`（`next_functions`）连接，形成反向计算图。
- 叶张量的 `grad_fn` 为 `None`，指向它的反向边可连接 `AccumulateGrad`，由该节点更新 `.grad`。

---

## 6. 总结

对一次训练迭代，先检查损失的计算时刻，再看参数梯度是否仍然存在。若 eager 与编译后的执行差异来自输入条件，可从 [图捕获与后端代码生成](/pytorch/05-advanced-topics/01-compiler-stack-overview/) 的最小实验继续。
