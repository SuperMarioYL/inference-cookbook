---
title: "Guard 保护机制"
description: "用 4、8、4 三次输入验证候选条目的复用，区分 guard 失败、重新捕获与编译限制。"
weight: 6
---

一段函数可以有多份编译结果。每份结果附带一组使用条件，称为 guard。只要有一份满足当前输入，就能复用它。

## 1. 概述

下面固定数据类型、设备和函数，只改变向量长度。关闭动态形状以便观察两个独立缓存条目。请在新进程运行，假设仍有编译额度。

```python
import torch

captures = []
def observe(gm, inputs):
    captures.append(gm)
    return gm.forward

def f(x):
    return x.sin() + 1

compiled = torch.compile(f, backend=observe, dynamic=False)
counts = []
for length in (4, 8, 4):
    x = torch.arange(length, dtype=torch.float32)
    torch.testing.assert_close(compiled(x), f(x))
    counts.append(len(captures))
print(counts)  # [1, 2, 2]
assert counts == [1, 2, 2]
```

{{< stateboard >}}
title: "输入条件怎样命中已有专门化"
rows: ["长度", "缓存中已有", "本次执行", "累计捕获"]
steps:
  - title: "长度 4"
    detail: "尚无候选，捕获并保存 A。"
    cells: [["4"], ["A"], ["新建 A"], ["1"]]
    focus: [[1, 0], [3, 0]]
  - title: "长度 8"
    detail: "A 的静态长度不符，暂无其他匹配项，生成 B。"
    cells: [["8"], ["A、B"], ["新建 B"], ["2"]]
    focus: [[1, 0], [3, 0]]
  - title: "回到长度 4"
    detail: "即便先检查 B 并失配，A 仍然适用。"
    cells: [["4"], ["A、B"], ["复用 A"], ["2"]]
    focus: [[2, 0]]
{{< /stateboard >}}

这里计数的是交给后端的 FX 图。使用 `TORCH_LOGS="guards,recompiles"` 启动脚本可以对照实际条件与重新编译原因。

---

## 2. 前置知识

阅读本文之前，建议先了解以下内容：

| 概念 | 说明 |
|------|------|
| `torch.compile` 基本用法 | 了解如何使用 `torch.compile` 装饰器 |
| Dynamo 追踪流程 | 了解 Dynamo 如何拦截字节码并构建 FX Graph |
| FX Graph | 了解 PyTorch FX 中间表示的基本概念 |
| Python 字节码 | 基本了解 CPython 的 frame 和 code object |

### 2.1 核心源码文件

| 文件路径 | 职责 |
|---------|------|
| `torch/_dynamo/guards.py` | Guard 系统的核心实现，包括 `GuardBuilder`、`CheckFunctionManager` |
| `torch/_guards.py` | Guard 基础类型定义，如 `Guard`、`GuardSource`、`GuardBuilderBase` |
| `torch/_dynamo/mutation_guard.py` | 对象变更追踪，检测 `nn.Module` 的属性变化 |
| `torch/_dynamo/convert_frame.py` | Guard 检查的调用入口，重编译决策 |
| `torch/_dynamo/cache_size.py` | 缓存大小管理，重编译次数限制 |
| `torch/_dynamo/config.py` | Guard 相关的配置项 |

---

## 3. Guard 的生命周期

下图描述常规缓存查找。首次运行时没有候选，直接来到是否可以捕获的判断。

```mermaid
flowchart TD
    A["收到一次调用"] --> B{"还有未检查的候选？"}
    B -->|"有"| C{"这一份的条件全满足？"}
    C -->|"否，换下一份"| B
    C -->|"是"| D["执行已有结果"]
    B -->|"没有"| E{"允许捕获新图？"}
    E -->|"是"| F["捕获、存入缓存并执行"]
    E -->|"否"| G["按配置回退或报告错误"]
```

### 3.1 生命周期各阶段详解

**阶段 1 - 追踪与收集**：Dynamo 追踪用户代码时，每当访问一个外部变量（函数参数、全局变量、闭包变量等），都会记录该变量的"来源"（Source）以及需要对其施加的 guard 类型。

**阶段 2 - Guard 构建**：追踪完成后，`GuardBuilder` 遍历所有收集到的 guard 需求，将其转化为具体的检查逻辑。大部分 guard 最终被安装到 C++ 层的 `GuardManager` 树形结构中。

**阶段 3 - Guard 编译**：`CheckFunctionManager` 将所有 guard 整合为一个高效的检查函数。C++ 实现的 `RootGuardManager` 负责快速执行这些检查。

**阶段 4 - 运行时检查**：每次函数调用时，Dynamo 从缓存链表头部开始，依次对每个缓存条目运行其 guard 函数。第一个通过的缓存条目就是要复用的编译结果。

---

## 4. Guard 类型详解

Dynamo 定义了多种 guard 类型，每种类型对应不同的检查策略。理解这些类型是掌握 guard 机制的关键。

### 4.1 类型总览

| 条件 | 检查什么 | 可尝试的变化 |
| --- | --- | --- |
| TENSOR_MATCH | 张量的类型、设备、大小和步幅等 | 把长度 4 换成 8 |
| EQUALS_MATCH | 被特化的常量值 | 改变一个参与分支的标量 |
| TYPE_MATCH | 对象类型 | 替换输入类 |
| ID_MATCH | 对象身份 | 替换被追踪的对象 |

### 4.2 TENSOR_MATCH

`TENSOR_MATCH` 是最核心的 guard 类型，负责检查 tensor 的各种元数据属性是否与编译时一致。

**检查项包括：**

| 属性 | 说明 |
|------|------|
| `dtype` | 数据类型（float32, int64 等） |
| `device` | 所在设备（cpu, cuda:0 等） |
| `requires_grad` | 是否需要梯度 |
| `ndimension` | 维度数量 |
| `size` | 各维度大小 |
| `stride` | 各维度步长 |
| dispatch keys | 调度键集合 |
| Python type | Python 类型（Tensor, Parameter 等） |

源码位于 `torch/_dynamo/guards.py` 的 `GuardBuilder.TENSOR_MATCH` 方法：

```python
# torch/_dynamo/guards.py (简化)
def TENSOR_MATCH(self, guard: Guard, value: Optional[Any] = None) -> None:
    if match_on_id_for_tensor(guard):
        # 对于 FX 图模块中的 tensor，ID 匹配即可
        self.ID_MATCH(guard)
    else:
        value = value if value is not None else self.get(guard)
        pytype = type(value)
        dispatch_keys = torch._C._dispatch_keys(value)

        # 获取 size/stride 元数据
        metadata = output_graph.input_source_to_sizes_strides[
            guard.originating_source
        ]
        size = convert_to_concrete_values(metadata["size"])
        stride = convert_to_concrete_values(metadata["stride"])

        # 安装 C++ 层的 tensor match guard
        guard_manager.add_tensor_match_guard(
            value, size, stride, tensor_name,
            verbose_code_parts, user_stack,
            pytype, dispatch_keys,
        )
```

`TENSOR_MATCH` 的重要特性：
- 在非导出模式下，guard 逻辑被下沉到 C++ 层执行（`guards.cpp`），性能远优于 Python 检查
- 同时会安装 **no tensor aliasing guard**，确保不同输入 tensor 不是同一个对象的别名
- 被默认纳入 **diff guard manager**，用于优化重复检查

### 4.3 EQUALS_MATCH

`EQUALS_MATCH` 使用 Python 的 `==` 运算符进行值相等性检查，适用于不可变（或准不可变）类型：

```python
# 适用类型包括：
# int, float, bool, str, bytes, NoneType, type,
# tuple, frozenset, slice, range, torch.Size, ...
```

典型场景：

```python
@torch.compile
def fn(x, mode="train"):
    if mode == "train":
        return x * 2
    return x

# Dynamo 会为 mode 生成 EQUALS_MATCH guard:
# guard: L['mode'] == 'train'
```

源码中有一些特殊处理：
- `float("nan")` 无法通过 `==` 比较，因此使用 `math.isnan` 检查
- 对于可变类型（`list`, `set`），会进行 `deepcopy` 以避免指针相等性优化带来的误判

### 4.4 TYPE_MATCH

`TYPE_MATCH` 检查对象的类型是否与编译时一致，使用 `id(type(x)) == expected_type_id` 进行比较：

```python
def TYPE_MATCH(self, guard: Guard) -> None:
    value = self.get(guard)
    t = type(value)
    obj_id = self.id_ref(t, f"type({guard.name})")
    # 安装类型检查 guard
    self.get_guard_manager(guard).add_type_match_guard(
        obj_id, verbose_code_parts, guard.user_stack,
    )
```

典型场景：Dynamo 在追踪过程中遇到一个变量，需要确认其类型以决定追踪策略时，会安装 `TYPE_MATCH` guard。

### 4.5 ID_MATCH

`ID_MATCH` 是最严格的 guard 类型，检查对象身份（`id(x) == expected_id`）。这意味着必须是**完全相同的 Python 对象**（而不仅仅是值相等）。

```python
def ID_MATCH(self, guard: Guard, recompile_hint=None) -> None:
    # 如果 source 是 TypeSource，优化为 TYPE_MATCH
    if isinstance(guard.originating_source, TypeSource):
        return self.TYPE_MATCH(...)

    val = self.get(guard)
    id_val = self.id_ref(val, guard.name)
    # 安装 ID 检查 guard
    self.get_guard_manager(guard).add_id_match_guard(
        id_val, verbose_code_parts, guard.user_stack,
    )
```

典型使用场景：
- `nn.Module` 实例的身份检查（在 specialized mode 下）
- 全局对象引用（如 `torch.float32`、函数对象等）
- 闭包变量引用

`ID_MATCH` 为需要匹配身份的对象记录弱引用。在同一个参数位置换入另一个模块实例时，旧条目上的身份检查会失败。分析缓存增长时，可以按对象身份查看哪些条目服务于同一实例。

---

## 5. Guard 来源（GuardSource）

每个 guard 都有一个"来源"，标识该 guard 对应的变量是从哪里获取的。`GuardSource` 枚举定义了所有可能的来源：

```python
# torch/_guards.py
class GuardSource(enum.Enum):
    LOCAL = 0                                    # 函数局部变量
    GLOBAL = 1                                   # 全局变量
    LOCAL_SPECIALIZED_NN_MODULE = 2              # 特化的本地 nn.Module
    GLOBAL_SPECIALIZED_NN_MODULE = 3             # 特化的全局 nn.Module
    CONSTANT = 4                                 # 常量
    RANDOM_VALUE = 5                             # 随机数相关
    SHAPE_ENV = 6                                # 符号形状环境
    LOCAL_FSDP_MODULE = 7                        # 本地 FSDP 模块
    GLOBAL_FSDP_MODULE = 8                       # 全局 FSDP 模块
    BACKWARD_STATE = 9                           # 反向传播状态
    EPHEMERAL = 10                               # 临时变量
    SYNTHETIC_LOCAL = 11                         # 合成局部变量
    LOCAL_UNSPECIALIZED_NN_MODULE = 12           # 未特化的本地 nn.Module
    GLOBAL_UNSPECIALIZED_NN_MODULE = 13          # 未特化的全局 nn.Module
    LOCAL_UNSPECIALIZED_BUILTIN_NN_MODULE = 14   # 未特化的内置 nn.Module
    GLOBAL_UNSPECIALIZED_BUILTIN_NN_MODULE = 15  # 未特化的内置 nn.Module
    TEMP_LOCAL = 16                              # 临时局部变量
```

`GuardSource` 的分类直接影响 guard 的安装方式。例如，`SPECIALIZED_NN_MODULE` 来源的 guard 会对整个模块实例做 `ID_MATCH`，而 `UNSPECIALIZED_NN_MODULE` 来源则只 guard 模块的各个属性值。

---

## 6. GuardBuilder - Guard 构建器

`GuardBuilder` 是 guard 系统的核心类，负责在追踪完成后将收集到的 guard 需求转化为实际的检查逻辑。

### 6.1 架构概览

```mermaid
flowchart TD
    X["局部变量 x"] --> S["来源 LocalSource"]
    S --> T["需要检查的张量属性"]
    T --> B["GuardBuilder 安装检查"]
    B --> G["运行时从当前帧读 x"]
    G --> D{"形状等条件匹配？"}
    D -->|"否"| R["排除此候选"]
    D -->|"是"| C["继续检查其余条件"]
```

### 6.2 Guard 分发机制

每个 `Guard` 对象携带一个 `create_fn` 属性，指向 `GuardBuilder` 上对应的方法。当调用 `guard.create(builder)` 时，会触发分发：

```python
# torch/_guards.py 中的 Guard.create 方法
def create(self, builder: GuardBuilderBase) -> Any:
    return self.create_fn(builder, self)

# 使用示例：追踪期间创建 guard
guard = Guard(source, GuardBuilder.TENSOR_MATCH)
# 后续 guard.create(builder) 会调用 builder.TENSOR_MATCH(guard)
```

### 6.4 GuardManager 树

Guard 的实际检查逻辑被组织为一棵树，由 C++ 实现的 `RootGuardManager` 作为根节点。树的结构与变量的访问路径对应：

```
RootGuardManager
├── L['x']  (LocalSource)
│   ├── TENSOR_MATCH guard
│   └── .grad  (AttrSource)
│       └── TENSOR_MATCH guard
├── L['model']  (LocalSource)
│   ├── ID_MATCH guard
│   └── .__dict__  (GenericDict)
│       ├── ['_parameters']
│       │   └── ['weight']
│       │       └── TENSOR_MATCH guard
│       └── ['training']
│           └── EQUALS_MATCH guard
└── G['torch']  (GlobalSource)
    └── ID_MATCH guard
```

`get_guard_manager` 方法负责根据 guard 的 source 在树上定位或创建对应的 `GuardManager` 节点，然后在该节点上安装 guard。

---

## 7. Guard 函数的生成与运行时检查

### 7.1 CheckFunctionManager

`CheckFunctionManager` 是连接 guard 构建和运行时检查的桥梁。它的核心职责是：

1. 驱动 `GuardBuilder` 构建所有 guard
2. 将 guard 编译为高效的检查函数
3. 将检查函数与编译代码一起存入缓存

构建阶段把检查对象与相应的代码存入同一缓存条目。上一节的树说明如何从局部变量访问张量。A 与 B 可以各有自己的树和执行结果。

### 7.2 运行时 Guard 检查流程

以开头的第三次调用为例，值为 4 的长度不满足 B 的静态条件，但 A 足以处理这次输入。即便观察到一条条件失败，也不能据此断言又调用了后端。

Guard 检查在 C++ 层执行，核心是 `RootGuardManager.check_nopybind` 方法，它直接操作 Python 的 `f_locals` 字典，避免了 Python 层面的函数调用开销。

### 7.4 Diff Guard Manager

为了进一步优化 guard 检查性能，Dynamo 引入了 **Diff Guard Manager** 机制。核心思想是：如果之前的 guard 检查是因为某个特定 guard 失败的，那么下次检查时优先检查该 guard。

```python
# GuardManagerWrapper 中的 diff guard 逻辑
def collect_diff_guard_sources(self):
    # 遍历 guard 树，收集 fail_count > 0 的节点
    # 这些节点是"高风险"的，优先检查
    def visit(node):
        is_diff_guard_node = (
            node.get_source() in self.diff_guard_sources
            or node.fail_count() > 0
        )
        for child_mgr in node.get_child_managers():
            is_diff_guard_node |= visit(child_mgr)
        if is_diff_guard_node:
            self.diff_guard_sources.add(node.get_source())
        return is_diff_guard_node
    visit(self.root)
```

---

## 8. 重编译机制

### 8.1 Guard 失败与重编译触发

在没有候选可用、准备尝试重新编译时，可以遍历相关条目来解释各自为何失败。下列伪代码只记录原因，不负责决定是否允许重编译。

```python
# torch/_dynamo/guards.py
def get_and_maybe_log_recompilation_reasons(cache_entry, frame, backend):
    reasons = []
    while cache_entry is not None:
        reason = get_guard_fail_reason(
            cache_entry.guard_manager,
            cache_entry.code,
            frame.f_locals,
            cache_entry.compile_id,
            backend,
        )
        if reason:
            reasons.append(reason)
        cache_entry = cache_entry.next
    return reasons
```

### 8.2 缓存大小限制

[PyTorch 2.15 的 torch.compile 文档](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html) 说明了每个代码对象可缓存多个编译结果。默认 `recompile_limit` 为 8。达到限制且仍没有可用结果时，常规配置可退回 eager，要求报错的配置则会暴露失败。

### 8.3 ID_MATCH 与缓存大小

同一函数可以被不同对象调用。存在对象身份约束时，判断一组匹配对象对应的条目数，还要考虑同一代码对象的累计限制。后者避免反复出现新对象时缓存持续增长。具体计数与适用条件见 [cache_size.py](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_dynamo/cache_size.py) 和 [config.py](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_dynamo/config.py)。

---

## 9. 动态形状（Dynamic Shapes）

上面的 `dynamic=False` 例子分别记录两个静态长度。如果允许形状变化，Dynamo 可以用符号和约束描述一组长度。这取决于程序实际执行的操作。

### 9.2 手动标记 - mark_dynamic

用户可以通过 `torch._dynamo.mark_dynamic` 手动指定哪些维度是动态的：

```python
import torch

x = torch.randn(4, 8)
torch._dynamo.mark_dynamic(x, 0)  # 标记第 0 维为动态
torch._dynamo.mark_dynamic(x, 1, min=1, max=128)  # 标记第 1 维为动态，带约束

@torch.compile
def fn(x):
    return x.sum(dim=0)

fn(x)  # 编译时第 0 维是符号化的
```

标记后的 tensor 会带上 `_dynamo_dynamic_indices` 属性，guard 会检查新输入的动态维度是否是已编译版本动态维度的子集：

```python
# TENSOR_MATCH 中的动态维度 guard
if hasattr(value, "_dynamo_dynamic_indices"):
    dynamic_indices = value._dynamo_dynamic_indices
    code_part = (
        f"(({tensor_name}._dynamo_dynamic_indices"
        f".issubset({dynamic_indices})) "
        f"if hasattr({tensor_name}, '_dynamo_dynamic_indices') "
        f"else True)"
    )
```

### 9.3 自动动态形状

将开头的 `dynamic=False` 改为默认的 `dynamic=None`，再用 4、8、12 三个长度观察。某些维度可能变为符号维，具体条件以日志为准。

| 示例条件 | 长度 8 | 长度 12 |
| --- | --- | --- |
| 固定等于 4 | 不满足 | 不满足 |
| 固定等于 8 | 满足 | 不满足 |
| 只要求长度至少 2 | 满足 | 满足 |

表中只检查长度。其他条件仍须同时成立。某一条件失配时，仍按第 3 节查找其他候选。

相关配置项：

```python
# 是否启用自动动态形状（默认 True）
torch._dynamo.config.automatic_dynamic_shapes = True

# 自动动态标记的模式："dynamic" 或 "unbacked"
torch._dynamo.config.automatic_dynamic_shapes_mark_as = "dynamic"

# 是否默认假设静态形状（默认 True）
torch._dynamo.config.assume_static_by_default = True
```

---

## 10. Mutation Guard - 变更守卫

`MutationTracker`（`torch/_dynamo/mutation_guard.py`）是一个独立于主 guard 系统的补充机制，专门用于检测 `nn.Module` 属性的运行时变更。

### 10.1 工作原理

`MutationTracker` 通过 monkey-patch `__setattr__` 来拦截属性修改：

```python
class MutationTracker:
    db: ExactWeakKeyDictionary = ExactWeakKeyDictionary()

    def on_mutation(self, name: str) -> None:
        self.mutation_count += 1
        # 通知所有关联的 guarded_code 失效
        for ref in self.watchers:
            guarded = ref()
            if guarded is not None:
                guarded.invalidate(ref)

def ensure_patched(cls):
    """Monkey-patch cls.__setattr__ 以拦截属性修改"""
    original_setattr = cls.__setattr__

    def custom_setattr(self, key, value):
        try:
            MutationTracker.db[self].on_mutation(key)
        except KeyError:
            pass
        return original_setattr(self, key, value)

    cls.__setattr__ = custom_setattr
```

### 10.2 GenerationTracker

`GenerationTracker` 追踪 `nn.Module` 的创建时间点，用于检测在 `forward` 方法内部动态创建的模块：

```python
class GenerationTracker:
    generation: int = 0

    @classmethod
    def tag(cls, obj):
        cls.generation_values[obj] = cls.generation

    @classmethod
    def check(cls, obj):
        return (
            obj in cls.generation_values
            and cls.generation_values[obj] == cls.generation
        )
```

通过 monkey-patch `nn.Module.__init__`，每当一个新模块被创建时，都会被打上当前 generation 的标签。如果模块的 generation 值不等于当前 generation（说明是在当前追踪期间动态创建的），Dynamo 会采用不同的处理策略。

---

## 11. 实战示例

### 11.1 查看 Guard 信息

使用 `TORCH_LOGS` 环境变量可以输出详细的 guard 信息：

```bash
# 查看 guard 列表
TORCH_LOGS="+guards" python my_script.py

# 查看详细 guard（包含调用栈）
TORCH_LOGS="+verbose_guards" python my_script.py

# 查看重编译原因
TORCH_LOGS="recompiles" python my_script.py

# 查看详细重编译信息
TORCH_LOGS="recompiles_verbose" python my_script.py
```

### 11.2 观察 Guard 和重编译

```python
import torch

@torch.compile
def fn(x, flag):
    if flag:
        return x * 2
    return x + 1

# 第一次调用：编译并生成 guard
x = torch.randn(4, 4)
result1 = fn(x, True)
# Guard 集合包含：
#   TENSOR_MATCH(L['x']): shape=(4,4), dtype=float32, ...
#   EQUALS_MATCH(L['flag']): True

# 第二次调用：guard 全部通过，复用编译结果
x2 = torch.randn(4, 4)
result2 = fn(x2, True)  # 快速路径

# 第三次调用：flag 变化，EQUALS_MATCH 失败，触发重编译
result3 = fn(x2, False)  # 重编译
# 现在缓存中有两个条目，分别对应 flag=True 和 flag=False
```

### 11.3 动态形状实验

```python
import torch

@torch.compile
def fn(x):
    return x.sum()

# 静态 shape 编译
x1 = torch.randn(4, 8)
fn(x1)

# shape 变化，触发重编译
# 如果 automatic_dynamic_shapes=True，第 0 维和第 1 维会被自动标记为动态
x2 = torch.randn(8, 16)
fn(x2)

# 后续满足已有符号约束、dtype 和设备条件的输入可以复用缓存
x3 = torch.randn(32, 64)
fn(x3)  # 复用第二次的编译结果
```

### 11.4 手动控制缓存大小

```python
import torch._dynamo.config

# 增大缓存限制（允许更多重编译）
torch._dynamo.config.cache_size_limit = 64

# 在超过限制时立即报错（而非静默回退）
torch._dynamo.config.fail_on_recompile_limit_hit = True

# 在任何重编译时报错（用于调试）
torch._dynamo.config.error_on_recompile = True
```

### 11.5 Guard 对 nn.Module 的处理

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, use_relu=True):
        super().__init__()
        self.linear = nn.Linear(10, 10)
        self.use_relu = use_relu

    def forward(self, x):
        x = self.linear(x)
        if self.use_relu:
            x = torch.relu(x)
        return x

model = MyModel()
compiled = torch.compile(model)

x = torch.randn(4, 10)
compiled(x)

# 修改模块属性会触发 MutationTracker，使缓存失效
model.use_relu = False
compiled(x)  # 重编译，因为 mutation guard 检测到属性变化

# config.guard_nn_modules 控制是否对 nn.Module 的属性安装 guard
# 默认为 True
print(torch._dynamo.config.guard_nn_modules)  # True
```

---

## 12. 高级主题 - Guard 优化

### 12.1 Recursive Dict Tag 优化

对于 `nn.Module` 的 `__dict__`，Dynamo 支持一种"递归字典标签"优化（`use_recursive_dict_tags_for_guards`）。核心思路是：如果字典中所有值都是不可变的（包含 tensor），那么只需检查字典的 tag（版本号），就能快速判断整个子树是否有变化。

```python
# GuardManagerWrapper.find_tag_safe_roots 方法
# 识别 "tag safe" 节点：
# 1. 不可变值（tensor、基本类型等）
# 2. 嵌套的 tag safe 字典
# 3. 纯 nn.Module（仅暴露 __dict__）
#
# 对于 tag safe root，只需检查顶层字典的 tag 即可跳过整个子树
```

### 12.2 Guard 排序

Guard 在构建前会按照 `Guard.sort_key()` 排序：

```python
def sort_key(self):
    return (
        is_duplicate_input,      # 重复输入 guard 放最后
        self.source.value,       # 按 source 类型排序
        len(self.name),          # 短名称优先
        self.name,               # 字典序
        self.inner_create_fn().__code__.co_firstlineno,  # 定义顺序
    )
```

排序的目的是让简单、快速的 guard 先执行，这样如果它们失败了就能尽早退出，避免执行昂贵的 guard 检查。

### 12.3 Shape Env Guard

符号形状的 guard 表达式由 `ShapeEnv` 生成，安装在 guard 树的特殊位置。它们在所有 `TENSOR_MATCH` guard 之后执行，因为符号形状 guard 假设输入确实是 tensor：

```python
# shape_env guard 被分离到 builder.shape_env_code 中
# 确保在 tensor match guard 之后运行
self.shape_env_code: list[GuardCodeList] = []

# 最终安装
if builder.shape_env_code:
    install_symbolic_shape_guard(...)
```

---

## 13. 小结

| 概念 | 要点 |
|------|------|
| **Guard 是什么** | 编译结果有效性的运行时验证条件 |
| **核心 Guard 类型** | `TENSOR_MATCH`（tensor 元数据）、`EQUALS_MATCH`（值相等）、`TYPE_MATCH`（类型检查）、`ID_MATCH`（对象身份） |
| **GuardBuilder** | 将追踪期间收集的 guard 需求转化为 C++ 层 `GuardManager` 树中的检查逻辑 |
| **运行时检查** | 遍历缓存链表，C++ 层执行 guard 函数，全部通过则复用编译结果 |
| **重编译** | 没有可复用条目且配置允许时，才捕获新的专门化 |
| **动态形状** | 通过 `mark_dynamic` 或 `automatic_dynamic_shapes` 将 shape 从静态提升为符号化 |
| **Mutation Guard** | 通过 monkey-patch `__setattr__` 检测 `nn.Module` 属性变更，使缓存失效 |
| **性能优化** | Diff Guard Manager、Recursive Dict Tag、Guard 排序、C++ 实现 |

在 `TORCH_LOGS=recompiles` 的输出中找到第一次失败的 guard，再对照两次调用的形状、类型和对象身份。

---

## 14. 延伸阅读

### 14.1 源码导航

| 起点 | 路径 |
|------|------|
| Guard 创建 | `torch/_guards.py` -> `Guard` dataclass |
| Guard 构建 | `torch/_dynamo/guards.py` -> `GuardBuilder` |
| Guard 编译 | `torch/_dynamo/guards.py` -> `CheckFunctionManager` |
| Guard 检查入口 | `torch/_dynamo/convert_frame.py` -> `_compile` |
| 缓存管理 | `torch/_dynamo/cache_size.py` -> `exceeds_recompile_limit` |
| 动态形状 | `torch/_dynamo/decorators.py` -> `mark_dynamic` |
| C++ Guard 实现 | `torch/csrc/dynamo/guards.cpp` |

### 14.2 调试命令速查

```bash
# 查看所有 guard
TORCH_LOGS="+guards" python my_script.py

# 查看重编译原因
TORCH_LOGS="recompiles" python my_script.py

# 同时查看 guard 和重编译
TORCH_LOGS="+guards,recompiles" python my_script.py

# 生成 guard 性能 profile
TORCH_LOGS="guards" python my_script.py
# 日志中会包含 "Guard eval latency = X.XX us"
```

### 14.3 相关配置一览

```python
import torch._dynamo.config as config

config.cache_size_limit                  # 每帧最大缓存条目数 (默认 8)
config.accumulated_cache_size_limit      # 累计编译次数上限 (默认 256)
config.automatic_dynamic_shapes          # 自动动态形状 (默认 True)
config.assume_static_by_default          # 默认假设静态形状 (默认 True)
config.guard_nn_modules                  # 是否对 nn.Module 属性安装 guard (默认 True)
config.error_on_recompile                # 重编译时报错 (默认 False)
config.fail_on_recompile_limit_hit       # 超限时报错 (默认 False)
config.specialize_int                    # 是否特化 int 输入 (默认 False)
config.specialize_float                  # 是否特化 float 输入 (默认 False)
```

### 14.4 推荐阅读

- PyTorch 官方文档: [TorchDynamo Deep Dive](https://pytorch.org/docs/stable/torch.compiler_deepdive.html)
- PyTorch 官方文档: [Dynamic Shapes](https://pytorch.org/docs/stable/torch.compiler_dynamic_shapes.html)
- PyTorch 官方文档: [Troubleshooting](https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html)
- 本系列文档: Module 06 - Dynamo 其他章节
