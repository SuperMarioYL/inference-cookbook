---
title: "TorchInductor 概览"
description: "追踪 sin(x)+1，从 FX 图到逐点 IR、调度和实际生成的读写循环。"
weight: 7
---

一次加一和一次取正弦是否真的合成了单次遍历？运行下例时，先设置 `TORCH_LOGS=output_code`。从打印的输出路径反查代码，再看哪些步骤影响了决策。

```python
import torch

def f(x):
    return x.sin() + 1

x = torch.arange(1024, dtype=torch.float32)
torch.testing.assert_close(torch.compile(f, backend="inductor")(x), f(x))
```

查找读取 x、计算 sin、加一和写回输出的位置。若看见写出中间 sin 张量后又重新读取，就不是本例希望验证的单趟读写。不要只看源函数有几行。

## 1. 什么是 TorchInductor

TorchInductor 是 PyTorch 2.x 引入的**动态形状感知编译器后端**,作为 `torch.compile` 的默认后端,负责将 FX 图编译为高性能的机器代码。

### 核心特性

- **动态形状支持**: 使用符号形状(Symbolic Shapes)处理动态尺寸的张量
- **自动内核融合**: 智能融合多个算子为单一内核,减少内存访问
- **多后端代码生成**：2.15 的 codegen 目录包括 Triton、C++、CuTeDSL 和 NVGEMM 等路径。算子类型、设备架构、dtype 以及调优配置共同决定候选实现。[v2.15.0 后端源码](https://github.com/pytorch/pytorch/tree/v2.15.0/torch/_inductor/codegen)
- **设备无关**: 同时支持 CUDA、CPU、ROCm、MPS 等硬件

### 在 torch.compile 栈中的位置

[编译器栈概览](/pytorch/05-advanced-topics/01-compiler-stack-overview/) 用自定义后端记录了 FX 图。这里替换成 Inductor，让后端根据输入的形状、类型和设备安排计算。

**工作流程**:
1. **Dynamo** 捕获 Python 字节码,生成 FX Graph
2. **FX** 对图进行符号形状推导和优化
3. **Inductor** 将 FX Graph 编译为优化的内核代码
4. **Runtime** 执行生成的代码

---

## 2. 核心架构

### 整体架构

```mermaid
flowchart TD
    A["FX · sin 后加一"] --> B["lowering · 两个逐点计算"]
    B --> C{"迭代域与依赖允许融合？"}
    C -->|"允许且被选中"| D["循环内计算 sin 后加一"]
    C -->|"否则"| E["分别调度，核对中间读写"]
    D --> F["检查真实生成代码"]
    E --> F
```

### 核心组件

| 组件 | 文件 | 职责 |
|------|------|------|
| **GraphLowering** | `graph.py` | FX Graph → IR 转换 |
| **IR** | `ir.py` | 中间表示层(Pointwise、Reduction 等) |
| **Lowering** | `lowering.py` | 算子 → IR 映射(1000+ 算子) |
| **Scheduler** | `scheduler.py` | 融合决策、内存规划 |
| **Triton Codegen** | `torch/_inductor/codegen/triton.py` | 生成 Triton GPU 内核 |
| **C++ Codegen** | `torch/_inductor/codegen/cpp.py` | 生成 CPU C++ 内核 |
| **CodeCache** | `codecache.py` | 编译缓存管理 |
| **OutputCode** | `output_code.py` | 包装为可调用对象 |

---

## 3. 目录结构详解

| 要找的决定 | torch/_inductor 中的入口 |
| --- | --- |
| 谁进入编译 | compile_fx.py 的 compile_fx |
| 谁建中间表示 | graph.py 的 GraphLowering |
| 谁安排融合 | scheduler.py 的 Scheduler |
| 谁生成设备代码 | codegen 目录下对应后端 |

---

## 4. 核心编译流程

### compile_fx 主流程

以下为省略部分参数的伪代码。

```text
# torch/_inductor/compile_fx.py
def compile_fx(
    model: GraphModule,
    example_inputs: List[torch.Tensor],
    *,
    inner_compile=None,
    config_patches=None,
):
    """
    编译 FX GraphModule 为优化的可执行代码

    流程:
    1. 符号形状推导 (FakeTensorProp)
    2. FX passes 优化
    3. GraphLowering (FX → IR)
    4. Scheduler 融合决策
    5. Codegen 生成代码
    6. 编译并包装
    """
    return compile_fx_inner(
        model, example_inputs,
        cudagraphs=config.triton.cudagraphs,
        ...
    )
```

### 编译阶段流程图

{{< trace >}}
title: "区分编译与实际调用"
actors: ["调用方", "编译入口", "调度器", "生成物"]
steps:
  - {from: 0, to: 1, label: "传入图和样例", detail: "后端利用样例的形状和布局做推导。"}
  - {from: 1, to: 2, label: "安排计算", detail: "确定依赖、可融合范围和缓冲区。"}
  - {from: 2, to: 3, label: "生成可运行代码", detail: "将循环或库调用放入最终入口。"}
  - {from: 0, to: 3, label: "实际输入 x", detail: "运行时读取真实数据，复用条件由外层检查。"}
  - {from: 3, to: 0, label: "返回 sin(x)+1", detail: "与 eager 结果核对。"}
{{< /trace >}}

---

## 5. IR 中间表示

Inductor 使用分层的 IR 表示计算:

### IR 层级结构

| IR 例子 | 迭代域 | 依赖 |
| --- | --- | --- |
| Pointwise | 输出位置 i | sin(x[i]) 与加一可在同一位置完成 |
| Reduction | 输出行 i 与归约列 j | 求和需要收集同一行多个位置的贡献 |

**关键 IR 类型**:
- **Pointwise**: Element-wise 操作 (如 `add`, `relu`)
- **Reduction**: 归约操作 (如 `sum`, `max`, `softmax`)
- **View**: 零拷贝变换 (如 `transpose`, `reshape`)
- **Buffer**: 张量存储,包含 Layout 信息

---

## 6. 简单示例

### 使用 torch.compile

```python
import torch

# 定义模型
def model(x, y):
    a = x + y
    b = a * 2
    return b.sum()

# 编译模型
compiled_model = torch.compile(model, backend="inductor")

# 运行
x = torch.randn(1024, 1024, device="cuda")
y = torch.randn(1024, 1024, device="cuda")

result = compiled_model(x, y)
```

### 编译过程

先打印或检查本次捕获的 FX 图。下面是逻辑节点举例，实际名称可能随前端变化。

```text
x, y = 两个输入
a = add(x, y)
b = mul(a, 2)
out = sum(b)
```

加法与乘法具有相同的逐点迭代域，归约则需要处理多个位置。它们是否共用一次循环、是否拆成多个内核，由具体形状、设备与调度决定。以开篇方法查看真实输出代码，不能从三条算术指令直接推算启动次数。

---

## 7. 配置系统

Inductor 提供 400+ 配置选项,通过 `torch._inductor.config` 访问:

```python
import torch._inductor.config as config

# 调试选项
config.debug = True                    # 打印详细信息
config.trace.enabled = True            # 追踪编译过程

# 优化选项
config.epilogue_fusion = True          # 启用 epilogue 融合
config.max_autotune = True             # 最大化自动调优

# 代码生成选项
config.cpp_wrapper = True              # 使用 C++ wrapper
config.triton.cudagraphs = True        # 启用 CUDA Graphs

# 缓存选项
config.fx_graph_cache = True           # FX 图缓存
config.autotune_local_cache = True     # 自动调优缓存
```

### 关键配置类别

| 类别 | 配置项示例 | 用途 |
|------|----------|------|
| **融合** | `epilogue_fusion`, `pattern_matcher` | 控制内核融合策略 |
| **调优** | `max_autotune`, `coordinate_descent_tuning` | 自动调优行为 |
| **代码生成** | `cpp_wrapper`, `triton.unique_kernel_names` | 代码生成选项 |
| **调试** | `debug`, `trace.enabled`, `output_code` | 调试与追踪 |
| **性能** | `benchmark_kernel`, `epilogue_fusion_first` | 性能优化 |

---

## 8. 看一次融合有没有发生

以 `y = x.sin() + 1` 为例。用 `TORCH_LOGS=output_code` 启动 Python，调用编译后的函数，再打开日志中给出的生成文件。若同一个循环或 Triton 内核先做正弦、接着完成加法，中间的 `sin(x)` 就可以留在寄存器里。如果看到两个独立调用，沿两者之间的缓冲区读写追踪，就能找出这次融合停在了哪里。[编译日志与调试](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_troubleshooting.html)

## 9. 下一步

- **[编译管线流程](/pytorch/05-advanced-topics/01-compiler-stack-overview/)**: 深入 `compile_fx` 的完整流程
- **[IR 与 Lowering](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_inductor/lowering.py)**: 详解中间表示和算子降低
- **[调度器与融合](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_inductor/scheduler.py)**: 融合策略与内存优化
- **[Triton 代码生成](/pytorch/05-advanced-topics/08-triton-codegen/)**: GPU 内核生成细节
- **[C++ 代码生成](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_inductor/codegen/cpp.py)**: CPU 内核生成细节
- **[调试指南](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_troubleshooting.html)**: 调试技巧与常见问题

---

## 10. 关键文件速查

| 功能 | 文件路径 | 说明 |
|------|---------|------|
| 编译入口 | `torch/_inductor/compile_fx.py` | `compile_fx()`, `compile_fx_inner()` |
| 图降低 | `torch/_inductor/graph.py` | `GraphLowering` 类 |
| IR 定义 | `torch/_inductor/ir.py` | IRNode, Loops, Pointwise, Reduction |
| 算子映射 | `torch/_inductor/lowering.py` | `lowerings` 字典,1000+ 算子 |
| 融合调度 | `torch/_inductor/scheduler.py` | `Scheduler`, 融合逻辑 |
| Triton 生成 | `torch/_inductor/codegen/triton.py` | `TritonKernel` 类 |
| C++ 生成 | `torch/_inductor/codegen/cpp.py` | C++ codegen |
| 配置 | `torch/_inductor/config.py` | 所有配置选项 |

---

> **提示**: Inductor 是 PyTorch 2.x 的核心组件,理解其架构是深入 torch.compile 的关键。建议从编译流程开始,逐步深入 IR、调度和代码生成细节。
