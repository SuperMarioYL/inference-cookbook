---
title: "前向传播算法详解"
description: "追踪一组 Q 和三对 KV，分清异步搬运、消费、释放和末次写回。"
weight: 3
---

固定一个 Q 行块，按消费次序把三对输入叫作 KV0、KV1、KV2。只有两个缓冲槽，第三对会覆盖第一对。要决定能否覆盖，先看计算组是否读完对应的槽。这里的编号表示第几次访问，实际列块可以从右向左处理。
对照 [FA3 前向内核入口](https://github.com/Dao-AILab/flash-attention/blob/fa4-v4.0.0.beta39/hopper/flash_fwd_kernel_sm90.h) 中的工作项分配与两组线程分支。

## 目录

- [1. 前向传播的整体架构](#1-前向传播的整体架构)
- [2. Warp Specialization - Producer-Consumer 模式](#2-warp-specialization---producer-consumer-模式)
- [3. Producer 执行路径 - 数据加载](#3-producer-执行路径---数据加载)
- [4. Consumer 执行路径 - 计算主循环](#4-consumer-执行路径---计算主循环)
- [5. Pipeline 多阶段流水线](#5-pipeline-多阶段流水线)
- [6. IntraWGOverlap - 组内重叠优化](#6-intrawgoverlap---组内重叠优化)
- [7. Epilogue - 输出与 LSE 写回](#7-epilogue---输出与-lse-写回)
- [8. 完整执行时序](#8-完整执行时序)

---

## 1. 前向传播的整体架构

### 1.1 内核类结构

Flash Attention 的 SM90 前向内核由三个可替换的组件构成：

```cpp
// hopper/flash_fwd_kernel_sm90.h:27-28
template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class FlashAttnFwdSm90 {
```

| 组件 | 类名 | 职责 |
|------|------|------|
| **Mainloop** | `CollectiveMainloopFwdSm90` | Q/K/V 加载、QK GEMM、Softmax、PV GEMM |
| **Epilogue** | `CollectiveEpilogueFwd` | 输出 O 和 LSE 写回 HBM |
| **Scheduler** | `TileScheduler` | 分配 tile 到 SM |

这种模板组合设计允许通过编译期参数选择不同的实现变体（FP8、Paged KV、Varlen 等），而无需运行时分支。

### 1.2 线程组织

| 示意分组 | 职责 | 需要等待的条件 |
| --- | --- | --- |
| 搬运组 WG0 | 为本轮 K、V 安排可用槽 | 目标区域可覆盖 |
| 计算组 WG1 及适用的后续组 | 读共享区，计算分数和加权和 | 本轮数据已就绪 |

Hopper 的一个 warp group 含 128 个线程，具体数量由实例化的内核决定。

```cpp
// hopper/flash_fwd_kernel_sm90.h:74-78
static constexpr uint32_t NumLoadWarpGroups = 1;
static constexpr uint32_t NumMmaWarpGroups = size(TiledMmaPV{}) / NumThreadsPerWarpGroup;
static constexpr uint32_t MaxThreadsPerBlock = size(TiledMmaPV{}) + NumLoadWarpGroups * NumThreadsPerWarpGroup;
// NumMmaWarpGroups 可以是 1, 2, 或 3
```

**寄存器预算分配**：

| WG | 寄存器/线程 | 说明 |
|----|-----------|------|
| Producer (WG0) | 24~56 | 只需加载数据，寄存器需求低 |
| Consumer (WG1+) | 160~240 | 需要存储 MMA 累加器、Softmax 状态等 |

```cpp
// hopper/flash_fwd_kernel_sm90.h:82-83
static constexpr uint32_t LoadRegisterRequirement = NumMmaWarpGroups == 2 ? 24 : 32;
static constexpr uint32_t MmaRegisterRequirement = NumMmaWarpGroups == 2 ? 240 : 160;
```

通过 `warpgroup_reg_dealloc`（Producer）和 `warpgroup_reg_alloc`（Consumer），Hopper 架构可以动态调整每个 Warp Group 的寄存器分配，使寄存器利用最大化。

### 1.3 共享内存布局

```cpp
// hopper/flash_fwd_kernel_sm90.h:94-117
struct SharedStorage {
    struct TensorStorage {
        union {                     // Mainloop 和 Epilogue 共享内存重叠
            struct {
                padding_;           // 对齐填充
                mainloop;           // smem_q, smem_k, smem_v
            };
            epilogue;               // smem_o（与 smem_v 重叠）
        };
    } tensors;
    struct PipelineStorage {
        barrier_Q;                  // Q 加载同步
        barrier_O;                  // O 输出同步
        pipeline_k;                 // K 加载流水线状态
        pipeline_v;                 // V 加载流水线状态
        pipeline_vt;                // V 转置流水线状态 (FP8)
        smem_scheduler;             // 调度器共享内存
    } pipelines;
};
```

**关键设计**：`smem_o` 和 `smem_v` 通过 `union` 重叠。这是因为在 Epilogue 阶段写回 O 时，V 的共享内存已不再需要。这种内存复用节省了宝贵的共享内存空间。

---

## 2. Warp Specialization - Producer-Consumer 模式

### 2.1 核心思想

Hopper 架构引入了 **Warp Specialization**：不同的 Warp Group 执行不同的代码路径，通过异步流水线（Pipeline）进行同步。

{{< trace >}}
title: "Hopper 前向的交接顺序"
actors: ["搬运组", "槽 0", "计算组", "槽 1"]
steps:
  - {from: 0, to: 1, label: "写入 KV0", detail: "此刻槽 0 空闲。"}
  - {from: 1, to: 2, label: "KV0 就绪", detail: "消费方确认传输完成，开始更新这一组 Q 的行统计。"}
  - {from: 0, to: 3, label: "预取 KV1", detail: "只要槽 1 空闲，就能与读取槽 0 重叠。"}
  - {from: 2, to: 1, label: "读完并归还", detail: "槽 0 不再被引用后可供下一次写入。"}
  - {from: 0, to: 1, label: "写入 KV2", detail: "回到同一槽。所有可见块都消费完后才归一化和写回。"}
{{< /trace >}}

### 2.2 分支入口

```cpp
// hopper/flash_fwd_kernel_sm90.h:308-452
if (warp_group_idx == 0) {  // Producer
    cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();
    // ... TMA 加载逻辑
} else {  // Consumer
    cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
    // ... MMA 计算逻辑
}
```

注意 `warpgroup_reg_dealloc` 和 `warpgroup_reg_alloc` 的调用——Producer 释放多余的寄存器给 Consumer 使用，使得 Consumer 有足够的寄存器存储 MMA 的累加器。

---

## 3. Producer 执行路径 - 数据加载

### 3.1 Producer 的工作循环

```cpp
// hopper/flash_fwd_kernel_sm90.h:328-359（简化）
for (auto work_tile_info = scheduler.get_initial_work<IsProducerWarp>(params.scheduler);
     work_tile_info.is_valid(params.scheduler);
     work_tile_info = scheduler.get_next_work<IsProducerWarp>(params.scheduler, work_tile_info)) {

    // 1. 构造序列长度信息
    SeqlenInfo_t seqlen_info{bidb, shape_Q, shape_K, ...};

    // 2. 如果启用 AppendKV，先加载新的 KV
    if constexpr (AppendKV) {
        mainloop.load_kv_new(params.mainloop, pipeline_k_new, pipeline_v_new, ...);
    }

    // 3. 预取下一个 tile 的工作信息
    auto scheduler_prefetch = [&]() {
        scheduler.prefetch_next_work(params.scheduler, work_tile_info);
    };

    // 4. 加载 Q, K, V 到共享内存
    mainloop.load(params.mainloop, pipeline_k, pipeline_v, pipeline_vt,
                  smem_pipe_write, shared_storage, scheduler_prefetch, seqlen_info, block_coord, work_idx);
}
// 5. 通知所有流水线加载结束
mainloop.load_tail(pipeline_k, pipeline_v, pipeline_vt, smem_pipe_write, ...);
```

### 3.2 `mainloop.load()` 的内部流程

`CollectiveMainloopFwdSm90::load()` 方法执行以下步骤：

1. **加载 Q 到共享内存**：通过 TMA（或 cp.async）将 Q 块从 HBM 加载到 smem_q。Q 在整个 K/V 内层循环中保持不变
2. **计算有效的 N 块范围**：调用 `BlockMN::get_n_block_min_max()` 确定需要遍历的 K/V 块
3. **内层循环加载 K/V**：对每个有效的 N 块：
   - 通过 TMA 将 K_j 加载到 `smem_k[current_stage]`
   - 通过 TMA 将 V_j 加载到 `smem_v[current_stage]`
   - 推进流水线状态到下一个 stage
4. **调度器预取**：在加载间隙预取下一个 tile 的工作信息

### 3.3 TMA 异步加载

Hopper 的 TMA 可以按描述符异步搬运一个张量块。发起线程提交请求后，数据并不立刻可读。与逐线程准备 `cp.async` 地址相比，TMA 把多维地址计算的一部分交给硬件。对照[两条加载路径](/flashattention/03-cuda-kernel/05-kernel-sm80/)查看发起与等待。

TMA 加载完成后通过 Pipeline Barrier 通知 Consumer。

---

## 4. Consumer 执行路径 - 计算主循环

### 4.1 Consumer 的工作循环

```cpp
// hopper/flash_fwd_kernel_sm90.h:360-451（简化）
cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
TiledMmaPV tiled_mma_pv;

for (auto work_tile_info = scheduler.get_initial_work(params.scheduler);
     work_tile_info.is_valid(params.scheduler);
     /* work_tile_info 在 epilogue 前更新 */) {

    // 1. FP8 缩放因子调整
    float softmax_scale_log2 = params.mainloop.softmax_scale_log2;
    if constexpr (Is_FP8) {
        softmax_scale_log2 *= q_descale * k_descale;
    }

    // 2. 初始化 Softmax 和输出累加器
    Softmax softmax(softmax_scale_log2);
    Tensor tOrO = partition_fragment_C(tiled_mma_pv, ...);  // 输出寄存器

    // 3. 执行主循环 MMA
    bool tile_valid = mainloop.mma(
        params.mainloop, pipeline_k, pipeline_v, smem_pipe_read,
        tOrO, softmax, threadIdx.x, work_idx, seqlen_info, block_coord, shared_storage);

    // 4. 预取下一个 tile（在 epilogue 之前！）
    work_tile_info = scheduler.get_next_work(params.scheduler, work_tile_info);

    // 5. 写回结果
    if (tile_valid) {
        epilogue.store(params.epilogue, tOrO, softmax.row_sum, ...);
    } else {
        epilogue.store_zero(params.epilogue, ...);  // 全零 O, -inf LSE
    }
}
```

### 4.2 `mainloop.mma()` 的核心算法

`CollectiveMainloopFwdSm90::mma()` 是整个 Flash Attention 前向传播的计算核心。以下是其简化的算法流程：

```
函数 mma(params, pipeline_k, pipeline_v, acc_o, softmax):
    // 等待 Q 加载完成
    wait(barrier_Q)

    // 计算有效的 N 块范围
    [n_block_min, n_block_max] = BlockMN::get_n_block_min_max(...)
    if n_block_max <= n_block_min: return false  // 无需计算

    // 主循环：遍历 K/V 块
    for n_block = n_block_max - 1 downto n_block_min:  // 从后向前遍历
        // === Phase 1: QK GEMM ===
        wait(pipeline_k[stage])           // 等待 K 块加载完成
        acc_s = 0
        GMMA(acc_s, smem_q, smem_k)      // S = Q @ K^T

        // === Phase 2: Masking ===
        if is_causal or is_local:
            apply_causal_mask(acc_s)
        if has_softcap:
            acc_s = tanh(acc_s / softcap) * softcap

        // === Phase 3: Online Softmax ===
        scores_scale = softmax.max_get_scale<Is_first>(acc_s)
        softmax.online_softmax<Is_first>(acc_s)

        // === Phase 4: Rescale Output ===
        softmax.rescale_o(acc_o, scores_scale)

        // === Phase 5: PV GEMM ===
        wait(pipeline_v[stage])           // 等待 V 块加载完成
        GMMA(acc_o, acc_s, smem_v)        // O += P @ V

        release(pipeline_k[stage])        // 释放 K 共享内存
        advance(stage)                    // 推进到下一个 pipeline stage

    // === Phase 6: 最终归一化 ===
    final_scale = softmax.finalize()
    softmax.rescale_o(acc_o, final_scale)

    return true
```

### 4.3 从后向前遍历的原因

注意主循环是从 `n_block_max - 1` **递减**到 `n_block_min`：

```cpp
for n_block = n_block_max - 1 downto n_block_min
```

这是因为在 Causal Attention 中，边界处（需要 masking 的块）位于右上角。从后向前遍历意味着 **先处理需要 masking 的边界块，后处理完全有效的块**。这样可以在检测到当前块完全有效后，关闭后续块的 masking 检查，减少分支开销。

### 4.4 GMMA 矩阵乘法

Flash Attention 使用两种 GMMA 操作：

| GMMA | 作用 | 操作数来源 |
|------|------|-----------|
| `TiledMmaQK` | S = Q @ K^T | Q 从 smem 或寄存器，K 从 smem |
| `TiledMmaPV` | O += P @ V | P 从寄存器或 smem，V 从 smem |

GMMA（Grouped Matrix Multiply Accumulate）是 Hopper 的 warpgroup 级矩阵乘法指令，一次操作 128 个线程，在一个周期内完成一个 tile 的矩阵乘法。

---

## 5. Pipeline 多阶段流水线

### 5.1 流水线的目的

流水线的目标是 **重叠数据加载和计算**。当 Consumer 处理第 $j$ 个 K/V 块时，Producer 可以同时预加载第 $j+1$ 个块：

{{< timeline >}}
title: "预取下一对 KV，消费前一对"
unit: 阶段
ticks: [0, 1, 2, 3, 4]
tracks:
  - name: "搬运"
    bars: [[0, 1, "KV0"], [1, 2, "KV1"], [2, 3, "KV2"]]
  - name: "计算"
    bars: [[1, 2, "KV0"], [2, 3, "KV1"], [3, 4, "KV2"]]
steps:
  - {at: 1, title: "填充", detail: "第一对数据就绪后才可计算。"}
  - {at: 2, title: "交叠", detail: "计算 KV0 的同时预取 KV1，槽 0 在最后一次读完后释放。"}
  - {at: 3, title: "复用", detail: "KV2 可以写进槽 0，计算组读取槽 1 的 KV1。"}
  - {at: 4, title: "排空", detail: "加载结束后仍需消费 KV2。条长仅表示逻辑阶段。"}
{{< /timeline >}}

### 5.2 流水线阶段数

流水线的阶段数（`kStages`）决定了共享内存中 K/V 的缓冲区数量：

- `kStages = 2`：双缓冲，smem_k 有两个 slot，Producer 写一个的同时 Consumer 读另一个
- `kStages > 2`：更深的流水线，可以容忍更长的加载延迟

阶段数受限于共享内存大小。在 `mainloop_fwd_sm90_tma_gmma_ws.hpp` 中，共享内存按如下方式组织：

| 对象 | 一份的元素数 | kStages=2 的简化预算 |
| --- | --- | --- |
| Q | kBlockM × kHeadDim | 一份，行块不变 |
| K | kBlockN × kHeadDim | 两份，轮换槽 0、1 |
| V | kBlockN × kHeadDimV | 两份，轮换槽 0、1 |

这里只比较元素数。实际字节量还取决于类型、对齐和重用区域。

### 5.3 Barrier 同步机制

TMA Pipeline 使用两类 barrier：

1. **Producer Barrier**：Producer 完成 TMA 加载后 signal，Consumer wait 此 barrier 后才能读取共享内存
2. **Consumer Release**：Consumer 使用完共享内存后 release，Producer 可以在此 stage 写入新数据

例如槽 0 先供 KV0 使用，再供 KV2 使用。两个时点之间需要消费组归还槽 0。槽 1 的写入不以槽 0 的释放为条件。

---

## 6. IntraWGOverlap - 组内重叠优化

### 6.1 标准执行顺序的瓶颈

按顺序执行时，先计算 QK、生成本轮权重，再完成 PV 和输出更新，之后才开始下一轮。

`[QK GEMM]` 的结果需要先完成 Softmax 才能开始 `[PV GEMM]`，而 `[PV GEMM]` 完成后才能开始下一个 `[QK GEMM]`。

### 6.2 IntraWGOverlap 的优化

异步实现可先发射下一轮 QK，再发射使用已备好权重的上一轮 PV。计算方只需等到本步必要的操作完成，就能处理当前分数。在修改同一累加器前，还需确认对该寄存器的异步写入结束。

[前向内核实现](/flashattention/03-cuda-kernel/03-forward-kernel-impl/) 用同一时间轴对照这两种情况。实际顺序取决于内核模板，这里的逻辑依赖不代表精确耗时。

---

## 7. Epilogue - 输出与 LSE 写回

### 7.1 Epilogue 的触发

当 Consumer 完成一个 tile 的所有 K/V 块遍历后，进入 Epilogue 阶段：

```cpp
// hopper/flash_fwd_kernel_sm90.h:442-449
if (tile_valid) {
    epilogue.store(params.epilogue, tOrO, softmax.row_sum, shared_storage,
                   tiled_mma_pv, threadIdx.x, block_coord);
} else {
    epilogue.store_zero(params.epilogue, threadIdx.x, block_coord);
}
```

### 7.2 写回的内容

| 数据 | 来源 | 目标 | 用途 |
|------|------|------|------|
| O (输出) | `tOrO` 寄存器 | `gO` (HBM) | Attention 的最终输出 |
| LSE | `softmax.row_sum` | `gLSE` (HBM) | 反向传播需要的 log-sum-exp |

### 7.3 O 的写回方式

O 的写回有两种路径：

1. **TMA Store**（`Use_TMA_O = true`）：
   - Consumer 将 `tOrO` 从寄存器写入 `smem_o`（与 `smem_v` 共享内存重叠）
   - 然后通过 TMA 将 `smem_o` 异步写回 HBM
   - 适用于标准（非 varlen、非 GQA packed）场景

2. **Direct Store**（`Use_TMA_O = false`）：
   - Consumer 直接通过全局内存写指令将 `tOrO` 写回 HBM
   - 用于 varlen 或 PackGQA 场景，因为这些场景的内存布局不适合 TMA 的连续块传输

### 7.4 Split 模式的 Epilogue

当使用 Split-K 时，每个 split 产生一个局部的 $(O_\text{partial}, \text{LSE}_\text{partial})$。这些部分结果被写入临时缓冲区，随后由单独的 **combine kernel**（`flash_fwd_combine_kernel.h`）合并：

$$
O_\text{final} = \frac{\sum_s \exp(\text{LSE}_s - \text{LSE}_\text{max}) \cdot O_s}{\sum_s \exp(\text{LSE}_s - \text{LSE}_\text{max})}
$$

---

## 8. 完整执行时序

### 8.1 单个 Tile 的执行流程

```mermaid
flowchart TD
    Q["读取当前工作项的 Q"] --> A["取得一对 KV"]
    A --> C["等待该槽就绪并更新行统计"]
    C --> R["归还已读完的槽"]
    R --> D{"还有可见的块？"}
    D -->|"有"| A
    D -->|"无"| E["归一化并写 O 和所需统计量"]
```

### 8.2 多 Tile 的持久化执行

持久化内核中，Producer 和 Consumer 都在一个大循环中处理多个 tile：

{{< stateboard >}}
title: "同一个线程块领取两项工作"
rows: ["工作项", "当前查询", "累计量"]
steps:
  - title: "第一项"
    detail: "按需要读取可见 KV。"
    cells: [["tile 0"], ["Q0"], ["更新 u₀"]]
    focus: [[1, 0], [2, 0]]
  - title: "完成并领取"
    detail: "已经计算完成的输出交给 epilogue，调度器可提前提供下一任务的信息。"
    cells: [["交接"], ["Q0"], ["写 O₀"]]
    focus: [[2, 0]]
  - title: "第二项"
    detail: "不能把上次的行统计带入另一组查询。"
    cells: [["tile 1"], ["Q1"], ["重置 u₁"]]
    focus: [[1, 0], [2, 0]]
{{< /stateboard >}}

注意 Consumer 在调用 Epilogue **之前** 就已经通过 `scheduler.get_next_work()` 获取了下一个 tile 的信息。这允许 Producer 在 Consumer 执行 Epilogue 的同时开始加载下一个 tile 的数据。

### 8.3 性能关键路径

在 profiler 中先找等待 K、V 就绪的时间，再检查矩阵乘与行统计是否有重叠，最后看输出写回是否延长本轮执行。各段可能重叠，缺乏对应测量时无法给出固定占比。

---

## 总结

Flash Attention 的 SM90 前向传播内核通过以下关键设计实现高性能：

| 设计 | 实现 | 效果 |
|------|------|------|
| **Warp Specialization** | Producer WG0 加载，Consumer WG1+ 计算 | 数据加载与计算重叠 |
| **TMA 异步加载** | 硬件级 HBM → SRAM 传输 | 零 warp 周期数据加载 |
| **多阶段 Pipeline** | K/V 双缓冲或多缓冲 | 隐藏加载延迟 |
| **IntraWG Overlap** | QK 和 PV GEMM 部分重叠 | 减少计算间隙 |
| **寄存器动态分配** | Producer 少寄存器，Consumer 多寄存器 | 最大化寄存器利用 |
| **SMEM 内存复用** | O 和 V 共享内存重叠 | 减少 SMEM 占用 |
| **持久化内核** | 每个 SM 处理多个 tile | 消除内核启动开销 |

> 更详细的 CUDA 内核代码逐行解析见 [前向内核实现解析](/flashattention/03-cuda-kernel/03-forward-kernel-impl/)。

---

## 导航

- 上一篇：[分块策略与调度](/flashattention/02-core-algorithm/02-tiling-strategy/)
- 下一篇：[反向传播算法详解](/flashattention/02-core-algorithm/04-backward-pass/)
- [返回目录](/flashattention/00-overview/overview/)
