---
title: "PyTorch 源码架构全景"
description: "从一次 CPU 加法辨认构建时的绑定生成、运行时的内核派发及编译路径。"
weight: 1
---

`torch.add(a, b)` 只写了一行。换一张设备、打开梯度记录，执行这行代码时经过的内核就可能不同。读 PyTorch 2.15 源码，可以沿这次加法找三个入口。

## 从 Python 调用到设备内核

```python
import torch
a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])
print(torch.add(a, b))  # tensor([5., 7., 9.])
```

构建 PyTorch 时，torchgen 根据声明生成绑定和注册代码。运行上面的脚本时，调用方直接使用已安装的实现。实线跟踪本次计算，虚线表示构建产物的来源。

```mermaid
flowchart TD
    G["构建时 · torchgen"] -.-> B["参数绑定"]
    G -.-> T["算子注册表"]
    A["运行时 · torch.add"] --> B
    B --> D["Dispatcher"]
    D -->|"查 add.Tensor"| T
    T --> C["CPU 实现"]
```

### 设计哲学 - 为什么要分三层

Python 绑定负责识别参数和重载。分发器把算子名、张量属性和线程状态联系到实现。实现层再安排真正的数据读写。要增加一种设备实现，可以从已有 schema 和注册入口着手，无须在每个 Python 调用处判断设备。

## 源码目录结构总览

下面的表格列出了 PyTorch 仓库中最重要的顶层目录及其职责：

| 目录 | 层次 | 核心职责 |
|------|------|----------|
| `torch/` | Python 层 | 用户直接使用的 Python API，包括 nn、optim、autograd 等 |
| `torch/csrc/` | C++ 绑定层 | Python-C++ 桥梁，包含 autograd 引擎、JIT、Dynamo 运行时 |
| `aten/src/ATen/` | 核心 C++ 层 | ATen 算子库，包含所有原生张量运算的实现 |
| `c10/core/` | 核心 C++ 层 | 最底层基础设施 - TensorImpl、Allocator、Dispatcher、Device |
| `torchgen/` | 代码生成 | 从 `native_functions.yaml` 生成 C++ 算子注册和 Python 绑定代码 |

### 第一层 - Python 层详解（`torch/`）

Python 层是用户直接接触的部分，也是 PyTorch "Pythonic" 体验的核心。以下是其主要子模块：

| 子目录 | 职责 | 典型入口 |
|--------|------|----------|
| `torch/nn/` | 神经网络模块定义，包含 `Module`、各种 Layer | `nn.Linear`, `nn.Conv2d` |
| `torch/optim/` | 优化器实现，包含 SGD、Adam 等 | `optim.Adam`, `optim.lr_scheduler` |
| `torch/autograd/` | 自动微分的 Python 端 API | `autograd.grad()`, `backward()` |
| `torch/cuda/` | CUDA 设备管理、Stream、Event | `torch.cuda.synchronize()` |
| `torch/distributed/` | 分布式训练相关 API | `DDP`, `FSDP`, `DeviceMesh` |
| `torch/_dynamo/` | TorchDynamo - Python 字节码级图捕获 | `torch.compile()` 的入口 |
| `torch/_inductor/` | TorchInductor - 从 FX 图生成优化代码 | Triton / C++ kernel 代码生成 |
| `torch/fx/` | FX 图 IR 系统 | `Graph`, `Node`, `GraphModule` |
| `torch/export/` | 模型导出，生成可部署的 ExportedProgram | `torch.export.export()` |
| `torch/_decomp/` | 算子分解，将复合算子拆解为基本算子 | decomposition 注册表 |
| `torch/library.py` | 自定义算子注册 API | `torch.library.custom_op` |

### 第二层 - C++ 绑定层详解（`torch/csrc/`）

绑定层是 PyTorch 中最"精密"的部分之一。它不仅仅是简单的 Python-C++ 桥梁，还承载了一些关键的运行时逻辑：

| 子目录 | 职责 |
|--------|------|
| `torch/csrc/autograd/` | Autograd 引擎核心实现 - 包括反向传播线程池、`Engine`、`Node`（旧称 `Function`） |
| `torch/csrc/dynamo/` | TorchDynamo 的 C++ 运行时部分 - `eval_frame` 的 C 扩展实现 |
| `torch/csrc/jit/` | TorchScript 编译器和运行时 - IR、Pass、Interpreter |
| `torch/csrc/distributed/` | 分布式 C++ 后端 - c10d ProcessGroup 的具体实现 |
| `torch/csrc/api/` | C++ Frontend（LibTorch）API |
| `torch/csrc/tensor/` | Python Tensor 对象的 C++ 绑定 |
| `torch/csrc/inductor/` | Inductor C++ 运行时辅助代码 |
| `torch/csrc/functorch/` | functorch（vmap、grad）的 C++ 实现 |

### 第三层 - 核心 C++ 层详解

核心 C++ 层分为两个主要部分 - ATen 和 c10，它们之间有明确的职责划分：

#### c10 - 基础设施层（`c10/core/`）

c10（取义 Caffe2 + PyTorch "ten" 合并）提供最底层、最核心的数据结构：

| 文件 | 职责 |
|------|------|
| `TensorImpl.h` | Tensor 的 C++ 实际实现，持有数据指针、形状、步长、设备信息 |
| `StorageImpl.h` | 底层存储 - 管理实际的内存块 |
| `Allocator.h` | 内存分配器抽象接口，CPU / CUDA 各有实现 |
| `DispatchKey.h` | 定义所有的 Dispatch Key（CPU、CUDA、Autograd 等） |
| `DispatchKeySet.h` | DispatchKey 的集合操作，用于分发决策 |
| `Device.h` | 设备抽象（CPU、CUDA:0 等） |
| `ScalarType.h` | 数据类型定义（float32、int64 等） |
| `Stream.h` | 设备流抽象，用于异步执行 |

#### ATen - 算子库（`aten/src/ATen/`）

ATen（A TENsor library）是 PyTorch 的算子核心：

| 子目录/文件 | 职责 |
|-------------|------|
| `native/` | 所有原生算子的 C++ 实现（超过 2000 个算子） |
| `native/cpu/` | CPU 特化的算子 kernel（含 SIMD 向量化） |
| `native/cuda/` | CUDA 特化的算子 kernel |
| `core/` | ATen 核心 - Tensor 类定义、Dispatch 系统集成 |
| `cuda/` | CUDA 设备相关基础设施 |
| `Tensor.h` | 用户直接使用的 Tensor 类，是 TensorImpl 的智能指针包装 |
| `TensorIterator.h` | 高性能逐元素运算框架 |
| `Dispatch.h` | 算子分发宏 |

#### torchgen - 代码生成器（`torchgen/`）

PyTorch 的一个重要特色是大量使用代码生成。`torchgen/` 读取 `aten/src/ATen/native/native_functions.yaml` 中的算子声明，自动生成：

- C++ 算子注册代码
- Python 绑定代码（`torch/_C/` 下的 `.pyi` 文件）
- 分发表注册
- 算子的 schema 信息

## 三层之间的通信机制

给两个 CPU 张量做逐元素加法。Python 代码只需要 `torch.add(a, b)`，下面沿一次普通的 float32 调用跟到结果。

{{< trace >}}
title: "两个 CPU 张量相加"
actors: ["Python", "绑定", "分发器", "CPU 内核"]
steps:
  - {from: 0, to: 1, label: "[1,2,3] 与 [4,5,6]", detail: "两边都是 float32 的一维张量。"}
  - {from: 1, to: 2, label: "aten::add.Tensor", detail: "根据参数选择接收两个张量的重载。"}
  - {from: 2, to: 3, label: "按 CPU 路径计算", detail: "为突出设备选择，省略可选的包装与重新分发。"}
  - {from: 3, to: 0, label: "结果 [5,7,9]", detail: "沿原调用链返回，三个位置各自相加。"}
{{< /trace >}}

### 通信机制的关键细节

**Python 到 C++ 的桥梁** - PyTorch 使用两种方式连接 Python 与 C++：

1. **CPython C API** - `torch/csrc/` 中大量使用原生 CPython API（`PyObject*`、`PyArg_ParseTuple` 等）来实现高性能绑定。这是 Tensor 方法和大部分算子的绑定方式。
2. **pybind11** - 部分较新的模块（如 `torch/csrc/distributed/`）使用 pybind11 简化绑定代码。

**Dispatcher 是枢纽** - 几乎所有的算子调用最终都通过 `c10::Dispatcher` 路由。Dispatcher 维护一张表，根据 Tensor 携带的 `DispatchKeySet`（包含设备类型、是否需要 Autograd 等信息）选择正确的 kernel。这是 PyTorch 实现"同一 API 适用不同设备和功能"的核心机制。

**代码生成串联全链路** - `torchgen/` 生成的代码是三层之间的粘合剂：它为每个算子同时生成 Python 绑定（连接第一层和第二层）和 Dispatcher 注册（连接第二层和第三层），确保算子声明、Python API、C++ 实现三者保持同步。

## 模块依赖关系

从加法向下查，`aten/src/ATen/native/BinaryOps.cpp` 处理算子逻辑，TensorIterator 描述逐元素遍历，[c10/core](https://github.com/pytorch/pytorch/tree/v2.15.0/c10/core) 则提供设备、类型和存储元数据。反过来查模块如何使用这些算子，见[模块与函数](/pytorch/04-code-walkthrough/04-functional-vs-module/)。

## 实战示例 - 追踪一个简单操作的完整链路

给前面那两个张量赋值，打印算子的实际输出。

```python
import torch

# 1. 创建 Tensor（Python 层）
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

# 2. 执行加法（三层协作）
c = a + b  # 等价于 torch.add(a, b)

# 3. 查看结果
print(c)  # tensor([5., 7., 9.])
```

定位刚才的加法，先在 [native_functions.yaml](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/native_functions.yaml) 查 `add.Tensor`。`torch/_C/_VariableFunctions.pyi` 给出类型声明，不包含设备计算代码。

**C++ 绑定** - 自动生成的包装函数：
```
torch/csrc/autograd/generated/  # 由 torchgen 自动生成
```

**Dispatcher 分发逻辑**：
```
c10/core/impl/LocalDispatchKeySet.h  # 线程局部的 DispatchKeySet
aten/src/ATen/core/dispatch/Dispatcher.h  # Dispatcher 核心实现
```

**ATen 原生算子**：
```
aten/src/ATen/native/BinaryOps.cpp  # add 算子的高层实现
aten/src/ATen/TensorIterator.h      # 逐元素运算框架
```

### 如何自己追踪调用链

安装包中的内部查询工具可以列出本机已注册的实现。它展示候选列表，要确认一次调用实际选择的路径，参见[派发调试](/pytorch/04-code-walkthrough/02-dispatch-codepath-debug/)。

```python
import torch
print(torch._C._dispatch_dump("aten::add.Tensor"))
```

## torch.compile 编译器栈的架构位置

PyTorch 2.0 引入的 `torch.compile()` 是一个横跨三层的重要特性，其架构位置如下：

```mermaid
flowchart TD
    P["Python 帧"] --> D["Dynamo 捕获计算"]
    D --> F["FX 图 · add"]
    F --> B["后端处理图"]
    B --> I["Inductor 调度"]
    I --> C["生成新内核"]
    I --> L["调用已有算子库"]
```

对 `torch.compile` 包装的函数，Dynamo 从 Python 帧捕获可追踪操作。捕获成功不代表一定会融合，输出代码和运行记录才能说明本次实际做了什么。参见[编译器栈](/pytorch/05-advanced-topics/01-compiler-stack-overview/)。

## 小结

用下表区分运行时入口与实现。

| 层次 | 目录 | 核心职责 | 语言 |
|------|------|----------|------|
| Python 层 | `torch/` | 用户 API、模型定义、编译器前端 | Python |
| C++ 绑定层 | `torch/csrc/` | Python-C++ 桥梁、Autograd 引擎、Dynamo 运行时 | C++（含 CPython API） |
| 核心 C++ 层 | `aten/`, `c10/` | 算子实现、TensorImpl、Dispatcher、内存管理 | C++ |

想看两个输入如何共享内存，读[张量视图](/pytorch/01-introduction/01-tensor-basics-tutorial/)。想查某个设备上为什么没有实现，读[算子注册](/pytorch/03-core-modules/08-operator-registration/)。

## 延伸阅读

- **本系列下一篇**: [01-build-and-dev-setup.md](/pytorch/00-overview/02-build-and-dev-env/) - 环境搭建与开发工作流
- **Module 1**: [Tensor 与 Storage 系统](/pytorch/01-introduction/01-tensor-basics-tutorial/) - 深入 TensorImpl 和内存管理
- **Module 5**: [算子分发系统](/pytorch/03-core-modules/07-dispatcher-core/) - Dispatcher 的完整工作机制
- **Module 6**: [TorchDynamo](/pytorch/05-advanced-topics/04-dynamo-tutorial/) - torch.compile 的图捕获原理
- **PyTorch 官方设计文档**: PyTorch RFC 和 dev-discuss 论坛中有大量架构讨论
- **PyTorch 官方 C++ 文档**: https://pytorch.org/cppdocs/ - LibTorch API 参考
