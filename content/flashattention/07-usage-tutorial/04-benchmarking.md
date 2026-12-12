---
title: "性能测试"
description: "按右下对齐与窗口交集精确统计有效计算量，区分首次调用、预热与热态 GPU 时间。"
weight: 4
---

计时前先确认两个实现看见相同的键。四行四列的因果注意力包含对角线，共用到 10 个位置。一个查询读取 8 项历史时则能看到全部 8 项。把两者都按一半长度估算，会给出不同程度的偏差。

## 目录

- [1. 概述](#1-概述)
- [2. FLOPS 计算方法](#2-flops-计算方法)
- [3. 基础 Benchmark](#3-基础-benchmark)
- [4. 使用 benchmark_attn.py](#4-使用-benchmark_attnpy)
- [5. 自定义 Benchmark](#5-自定义-benchmark)
- [6. 性能分析工具](#6-性能分析工具)
- [7. 如何记录和比较结果](#7-如何记录和比较结果)
- [8. 性能调优指南](#8-性能调优指南)

---

## 1. 概述

比较两个内核时，先固定 Q/K/V 的形状、dtype、mask 和前向或反向模式。预热后用设备事件给相同的一段计算计时。

{{< timeline >}}
title: "分开记录首次编译和热态 GPU 时间"
unit: 阶段
ticks: [0, 1, 2, 3, 4, 5, 6]
tracks:
  - name: "主机"
    bars: [[0, 2, "首次同步"], [2, 3, "预热"], [3, 5, "提交多次"], [5, 6, "等待"]]
  - name: "GPU"
    bars: [[1, 2, "首轮"], [2, 3, "预热"], [3, 5, "测量区间"]]
steps:
  - {at: 2, title: "冷启动", detail: "主机时钟包住第一次调用和同步，首次编译可能在这里发生。"}
  - {at: 3, title: "预热结束", detail: "等待相同输入形状的预热调用完成，再记开始事件。"}
  - {at: 5, title: "事件计时", detail: "同一 stream 的起止事件包住多次调用，单位由 elapsed_time 返回。"}
  - {at: 6, title: "读取结果", detail: "等待事件完成再除以次数。横轴仅表示顺序，不是实测毫秒。"}
{{< /timeline >}}

---

## 2. FLOPS 计算方法

### 2.1 注意力计算的 FLOPS

Flash Attention 的计算量由两个 GEMM 决定：

$$\text{FLOPs} = 2 \times B \times H \times S_q \times \bar{S}_k \times (d + d_v)$$

其中：
- $B$ = batch size
- $H$ = num_heads
- $S_q$ = query 序列长度
- $\bar{S}_k$ = 有效的 key 序列长度（考虑因果和窗口遮蔽后的平均值）
- $d$ = head_dim（QK 的维度）
- $d_v$ = head_dim_v（V 的维度，通常等于 $d$）
- 乘以 2 是因为矩阵乘法中每个元素需要一次乘法和一次加法

### 2.2 因果遮蔽的有效序列长度

对第 i 行，令 `c=i+Sk−Sq`，因果边界为 j≤c。窗口给出另一个闭区间。与 [0,Sk−1] 求交后，有效数为 `max(0, 右端−左端+1)`。将所有行的有效数相加，再除以 Sq，才是平均有效长度。等长纯因果时平均为 (Sk+1)/2。参见 [FA2 的窗口与因果定义](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/README.md)。

### 2.3 FLOPS 计算函数

以下函数在 CPU 上统计一次前向两次矩阵乘的有效工作量。适用于每条序列形状相同的 batch，变长场景逐条相加。未统计 softmax、无效填充和额外重算。

```python
def visible_pairs(sq, sk, causal=False, window_size=(-1, -1)):
    left, right = window_size
    count = 0
    for i in range(sq):
        center = i + sk - sq
        lo = 0 if left == -1 else max(0, center - left)
        hi = sk - 1 if right == -1 else min(sk - 1, center + right)
        if causal:
            hi = min(hi, center)
        count += max(0, hi - lo + 1)
    return count

def flops(batch, nheads, seqlen_q, seqlen_k, headdim, headdim_v=None,
          causal=False, window_size=(-1, -1)):
    dv = headdim if headdim_v is None else headdim_v
    pairs = visible_pairs(seqlen_q, seqlen_k, causal, window_size)
    return 2 * batch * nheads * pairs * (headdim + dv)

assert visible_pairs(4, 4, True) == 10
assert visible_pairs(2, 5, True) == 9
assert visible_pairs(4, 4, True, (1, 0)) == 7
assert visible_pairs(1, 8, True) == 8
assert visible_pairs(5, 2, True) == 3
```

### 2.4 TFLOPS 计算

若计时为毫秒，先换成秒。例如假设一次前向为 0.5 ms，下列数字只演示换算。

```python
work = flops(8, 32, 2048, 2048, 128, causal=True)
assert work == 275_012_124_672
time_ms = 0.5
print(work / (time_ms * 1e9))  # 约 550.02 TFLOP/s
```

---

## 3. 基础 Benchmark

### 3.1 使用 benchmark 工具函数

Flash Attention 提供了便捷的 benchmark 工具：

```python
from flash_attn.utils.benchmark import (
    benchmark_forward,
    benchmark_backward,
    benchmark_combined,
    benchmark_all,
)
from flash_attn import flash_attn_func
import torch

# 创建测试数据
batch, seqlen, nheads, headdim = 8, 2048, 32, 128
q = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.bfloat16)
k = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.bfloat16)
v = torch.randn(batch, seqlen, nheads, headdim, device='cuda', dtype=torch.bfloat16)

# 前向 benchmark
out, time_fwd = benchmark_forward(
    flash_attn_func, q, k, v,
    causal=True,
    repeats=30,
    verbose=True,
    desc='Flash Attention Forward'
)

# 反向 benchmark
_, time_bwd = benchmark_backward(
    flash_attn_func, q, k, v,
    causal=True,
    repeats=30,
    verbose=True,
    desc='Flash Attention Backward'
)

# 前向 + 反向
_, time_combined = benchmark_combined(
    flash_attn_func, q, k, v,
    causal=True,
    repeats=30,
    verbose=True,
    desc='Flash Attention Fwd+Bwd'
)
```

### 3.2 使用 Triton do_bench

[Triton do_bench](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html) 的 warmup 与 rep 是以毫秒计的时间预算，和 CUDA Events 示例中指定的运行次数不同。

```python
from triton.testing import do_bench

# 返回毫秒级时间
time_ms = do_bench(
    lambda: flash_attn_func(q, k, v, causal=True),
    warmup=3,  # 毫秒
    rep=30,    # 毫秒
)
print(f"前向延迟: {time_ms:.3f} ms")

# 计算 TFLOPS
f = flops(batch, nheads, seqlen, seqlen, headdim, causal=True)
tflops = f / (time_ms * 1e-3 * 1e12)
print(f"吞吐量: {tflops:.1f} TFLOPS")
```

### 3.3 使用 CUDA Events（手动计时）

```python
# 最基础的 CUDA 计时
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

# Warmup
for _ in range(5):
    _ = flash_attn_func(q, k, v, causal=True)
torch.cuda.synchronize()

# 测量
start.record()
for _ in range(100):
    _ = flash_attn_func(q, k, v, causal=True)
end.record()
torch.cuda.synchronize()

avg_ms = start.elapsed_time(end) / 100
print(f"平均延迟: {avg_ms:.3f} ms")
```

---

## 4. 使用 benchmark_attn.py

### 4.1 基本运行

Flash Attention 仓库提供了完整的 benchmark 脚本：

```bash
cd hopper
python benchmark_attn.py
```

### 4.2 脚本结构

`hopper/benchmark_attn.py` 对比多个实现的性能：

| 实现 | 说明 |
|------|------|
| Flash2 | Flash Attention v2（通过 `flash_attn.flash_attn_interface`） |
| Flash3 | Flash Attention v3（通过 Hopper 扩展，当前命名空间为 `flash_attn_3.flash_attn_interface`） |
| cuDNN | NVIDIA cuDNN SDPA |
| Triton | Triton Fused Attention |

### 4.3 测试参数配置

```python
# hopper/benchmark_attn.py（关键参数）
repeats = 30                    # 每次测试重复 30 次
dropout_p = 0.0                 # 通常测试无 dropout
dtype = torch.bfloat16          # 数据类型

# 遍历的参数空间
for headdim in [64, 128, 256]:
    for batch_size, seqlen in [(8, 2048), (4, 4096), (2, 8192)]:
        for causal in [False, True]:
            # 运行 benchmark
            ...
```

### 4.4 结果输出格式

记录实际结果时保留 GPU、包版本、精度、batch、头数、两种序列长度和 mask。上面的假设输入若用 0.5 ms 完成，填 `有效工作量 275012124672 FLOP，550.02 TFLOP/s`。没有对应测量记录时不要将这个数字归给某种实现。

---

## 5. 自定义 Benchmark

### 5.1 训练场景测试

```python
import torch
from flash_attn import flash_attn_func
from flash_attn.utils.benchmark import benchmark_forward, benchmark_backward

def benchmark_training(batch, seqlen, nheads, headdim, causal=True, dtype=torch.bfloat16):
    """测量训练场景的完整性能"""
    q = torch.randn(batch, seqlen, nheads, headdim, device='cuda',
                   dtype=dtype, requires_grad=True)
    k = torch.randn(batch, seqlen, nheads, headdim, device='cuda',
                   dtype=dtype, requires_grad=True)
    v = torch.randn(batch, seqlen, nheads, headdim, device='cuda',
                   dtype=dtype, requires_grad=True)

    f = flops(batch, nheads, seqlen, seqlen, headdim, causal=causal)

    # 前向
    _, time_fwd = benchmark_forward(flash_attn_func, q, k, v, causal=causal,
                                    repeats=30, verbose=False)

    # 反向
    _, time_bwd = benchmark_backward(flash_attn_func, q, k, v, causal=causal,
                                     repeats=30, verbose=False)

    fwd_tflops = f / (time_fwd.mean * 1e12)
    bwd_tflops = f * 2.5 / (time_bwd.mean * 1e12)  # 反向约 2.5× 前向计算量

    print(f"Config: B={batch}, S={seqlen}, H={nheads}, D={headdim}, causal={causal}")
    print(f"  前向: {time_fwd.mean*1e3:.3f} ms  ({fwd_tflops:.1f} TFLOPS)")
    print(f"  反向: {time_bwd.mean*1e3:.3f} ms  ({bwd_tflops:.1f} TFLOPS)")
    print(f"  总计: {(time_fwd.mean + time_bwd.mean)*1e3:.3f} ms")

# 运行测试
configs = [
    (8, 2048, 32, 128),   # 标准 7B 模型配置
    (4, 4096, 32, 128),   # 长序列
    (2, 8192, 32, 128),   # 超长序列
    (16, 1024, 16, 64),   # 小模型大 batch
]

for batch, seqlen, nheads, headdim in configs:
    benchmark_training(batch, seqlen, nheads, headdim)
    print()
```

### 5.2 推理延迟测试

```python
from flash_attn import flash_attn_with_kvcache
from triton.testing import do_bench

def benchmark_decode(batch, seqlen_k, nheads, nheads_kv, headdim,
                     num_splits=0, dtype=torch.float16):
    """测量 decode 阶段的推理延迟"""
    q = torch.randn(batch, 1, nheads, headdim, device='cuda', dtype=dtype)
    k_cache = torch.randn(batch, seqlen_k, nheads_kv, headdim, device='cuda', dtype=dtype)
    v_cache = torch.randn(batch, seqlen_k, nheads_kv, headdim, device='cuda', dtype=dtype)
    cache_seqlens = torch.full((batch,), seqlen_k, dtype=torch.int32, device='cuda')

    time_ms = do_bench(
        lambda: flash_attn_with_kvcache(
            q, k_cache, v_cache,
            cache_seqlens=cache_seqlens,
            num_splits=num_splits,
            causal=True,
        ),
        warmup=5, rep=50,
    )

    # Decode 的带宽利用率
    kv_bytes = batch * seqlen_k * nheads_kv * headdim * 2 * dtype.itemsize  # K + V
    bandwidth_gb = kv_bytes / (time_ms * 1e-3) / 1e9

    print(f"Decode: B={batch}, S_k={seqlen_k}, H_q={nheads}, H_kv={nheads_kv}, D={headdim}")
    print(f"  延迟: {time_ms:.3f} ms")
    print(f"  KV 带宽: {bandwidth_gb:.1f} GB/s")
    print(f"  num_splits: {num_splits}")

# GQA decode 测试
benchmark_decode(batch=1, seqlen_k=4096, nheads=32, nheads_kv=8, headdim=128)
benchmark_decode(batch=32, seqlen_k=4096, nheads=32, nheads_kv=8, headdim=128)
benchmark_decode(batch=1, seqlen_k=32768, nheads=32, nheads_kv=8, headdim=128)
```

### 5.3 内存占用测试

```python
def benchmark_memory(batch, seqlen, nheads, headdim, causal=True):
    """测量峰值显存占用"""
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    q = torch.randn(batch, seqlen, nheads, headdim, device='cuda',
                   dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    mem_before = torch.cuda.max_memory_allocated() / 1e9

    out = flash_attn_func(q, k, v, causal=causal)
    out.sum().backward()

    mem_after = torch.cuda.max_memory_allocated() / 1e9

    # 对比标准注意力的理论内存
    # 标准注意力需要存储完整的 N×N 注意力矩阵
    attn_matrix_gb = batch * nheads * seqlen * seqlen * 2 / 1e9  # FP16

    print(f"Config: B={batch}, S={seqlen}, H={nheads}, D={headdim}")
    print(f"  Flash Attention 峰值显存: {mem_after:.2f} GB")
    print(f"  标准注意力矩阵大小: {attn_matrix_gb:.2f} GB")
    print(f"本次操作峰值增量: {mem_after - mem_before:.3f} GB")

benchmark_memory(4, 4096, 32, 128)
benchmark_memory(2, 16384, 32, 128)
```

---

## 6. 性能分析工具

### 6.1 Nsight Systems

```python
# 使用 PyTorch Profiler 收集 Nsight Systems 数据
from flash_attn.utils.benchmark import pytorch_profiler

pytorch_profiler(flash_attn_func, q, k, v, causal=True, backward=True)
# 生成 .json 文件，可在 Nsight Systems 中打开
```

命令行方式：

```bash
nsys profile --trace=cuda,cudnn,nvtx python my_benchmark.py
nsys-ui report.qdrep  # 可视化
```

### 6.2 Nsight Compute

针对单个 CUDA 内核的详细分析：

```bash
# 分析 Flash Attention 前向内核
ncu --set full \
    --target-processes all \
    --launch-count 1 \
    python my_benchmark.py
```

关注的指标：
- **Compute (SM) Throughput**：计算单元利用率
- **Memory Throughput**：内存带宽利用率
- **Achieved Occupancy**：SM 占用率
- **Warp Stall Reasons**：Warp 停顿原因

### 6.3 PyTorch Profiler

```python
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    record_shapes=True,
    with_stack=True,
) as prof:
    for _ in range(10):
        out = flash_attn_func(q, k, v, causal=True)
        torch.cuda.synchronize()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

---

## 7. 如何记录和比较结果

同一张表只放相同 GPU、shape、dtype、mask 和计时范围的数据。分别记录包及 tag、PyTorch/CUDA 版本、热身次数与测量次数。FA4 的首次 JIT 编译单列；FA2/FA3 记录是否已完成扩展编译。prefill 与单 token decode 使用各自的序列长度和 batch，直接比较每步耗时或 tokens/s。将本机的吞吐和形状一同记录，再对照论文的实验设置。[FA4 实验设置](https://arxiv.org/abs/2603.05451)

## 8. 性能调优指南

### 8.1 影响性能的关键因素

| 改变一项 | 保持不变 | 观察 |
| --- | --- | --- |
| 长度 | batch、头数、精度 | 有效 FLOPs 与耗时 |
| 头维 | 长度、掩码 | 实际内核与补齐开销 |
| 分段数 | KV 与查询 | 合并开销和输出误差 |
| 精度 | 相同注意力定义 | 数值误差和延迟 |

### 8.2 序列长度

用同一实现分别测多个长度，报告具体形状。因果和局部注意力都应按有效对数重新计数。

### 8.3 Head Dimension

先核对当前版本支持的维度，用实际内核名确认是否走了带补齐的分支。

### 8.4 Batch 与 Heads

用更多任务换取吞吐，可能提高单次请求的延迟。保留每批时间和每秒处理的 token 数。

### 8.5 Decode 场景优化

优先比较自动选择和不拆分的结果。`pack_gqa` 是此处 FA3 的选项，不应直接传给 FA2 稠密函数。预分配与分页可用 [KV Cache 的容量示例](/flashattention/06-advanced-features/02-kv-cache-inference/) 估算空间，延迟需分别测量。

---

## 导航

- 上一篇：[推理优化](/flashattention/07-usage-tutorial/03-inference-optimization/)
- 下一篇：[术语表](/flashattention/08-appendix/01-glossary/)
- [返回目录](/flashattention/00-overview/overview/)
