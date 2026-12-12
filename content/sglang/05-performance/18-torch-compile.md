---
title: "Torch Compile"
weight: 2
description: "区分编译缓存、算子融合和 CUDA Graph 重放，用同一个逐元素表达式核对结果与设备开销。"
---

计算 `y = (x + 1) × 3` 时，可以先把 `x + 1` 写到一个中间张量，交给第二个算子读取。若编译器把两步融合为一个内核，中间值可能留在寄存器中。两种方式的数值应该一致，执行成本则要靠测量区分。

## 一次可能的内核融合

{{< stateboard >}}
title: "两个逐元素算子共用一份中间值"
rows: ["观察项", "分两次执行", "融合执行"]
steps:
  - title: "先算 2＋1"
    detail: "两条路径得到相同的 3。左侧假定保存整个中间张量，右侧暂存本线程的计算结果。"
    cells: [["中间值", "保存位置"], ["3", "显存"], ["3", "寄存器"]]
    focus: [[1, 0], [2, 0]]
  - title: "乘以 3"
    detail: "第二个内核重新读取 3。融合路径直接使用暂存值。两边都需要把最终结果写出。"
    cells: [["输出", "中间显存访问"], ["9", "写后再读"], ["9", "无往返"]]
    focus: [[1, 1], [2, 1]]
{{< /stateboard >}}

如果有 N 个 FP32 元素，省掉一次完整中间张量的写和读，理论上少了 8N 字节逻辑访问。这没有考虑缓存命中或实际内核选择。编译器能否融合要看生成的代码与采样结果。

## 在 PyTorch 中分别测第一次和后续调用

以下独立例子需要支持 TorchInductor 的 PyTorch 与编译环境。优先用 CUDA，若无 CUDA 则尝试 CPU。计时包含 Python 调用和必要的同步。若想测纯设备时间，应另用 CUDA event。

```python
from time import perf_counter
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(1 << 20, device=device)

def transform(x):
    return (x + 1) * 3

def sync():
    if x.is_cuda:
        torch.cuda.synchronize()

def measure(fn, repeats):
    sync()
    start = perf_counter()
    for _ in range(repeats):
        result = fn(x)
    sync()
    return result, (perf_counter() - start) * 1000 / repeats

compiled = torch.compile(transform)
reference, _ = measure(transform, 3)
actual, first_ms = measure(compiled, 1)
torch.testing.assert_close(actual, reference)
measure(compiled, 3)
for fn in (transform, compiled):
    y, mean_ms = measure(fn, 30)
    torch.testing.assert_close(y, reference)
    print(f"{mean_ms:.3f} ms per call")
print(f"first compiled call: {first_ms:.3f} ms")
```

第一轮可能包含编译，也可能使用已有磁盘缓存。另起同环境进程记录缓存重用。要验证融合，观察实际内核数与中间张量读写。仅靠用时变短无法定位原因。对照 [PyTorch 的编译入口](/pytorch/05-advanced-topics/01-compiler-stack-overview/) 检查输入形状变化带来的重新捕获。

## 哪些解码批次进入编译

SGLang 0.5.23 的[运行参数说明](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/server_arguments.mdx)将 `--enable-torch-compile` 标为缺少维护、可能报错的功能。做对照实验前，先保留关闭编译时能运行的配置。上面的 PyTorch 例子跑通不等于整个模型后端都能编译。

[批量选择函数](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py#L65-L110)先整理捕获的批量列表，再在启用编译时按 `--torch-compile-max-bs` 筛出参与编译的子集。假设经过对齐、容量过滤后的 `capture_bs` 为 [1,2,4,8,16]。

| 设置 | compile_bs | 批量 16 |
|---|---|---|
| 未开启编译 | 空 | 仍可有捕获图 |
| 开启且上限 8 | 1、2、4、8 | 仍在捕获列表，未选入编译 |
| 开启且上限 16 | 1、2、4、8、16 | 同时进入两个列表 |

编译改变算子的实现，[CUDA Graph](/sglang/05-performance/17-cuda-graph/)重用一次提交的执行序列。比较时把未优化、仅编译、仅图重放和可用时的组合分开，分别记录首次启动、缓存复用后启动和预热后每步的时间。可继续看[解码图捕获处](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L1344-L1363)和[编译缓存说明](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/references/torch_compile_cache.mdx)。
