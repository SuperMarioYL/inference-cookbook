---
title: "MooncakeBackend 中的张量与异步工作"
weight: 2
description: "沿 v0.3.14 的 PyTorch 绑定追踪点对点和集合操作，解释 CPU 与 CUDA Work 的完成语义。"
---

在 PyTorch 中发起一个异步操作后，拿到 `Work` 时可以立刻读结果吗？以 Mooncake v0.3.14 的进程组适配为例，答案取决于通信是否完成、是否需要把结果从临时区复制回原张量，以及接下来在哪条流上读取。

## 先找到本版的实现

PyTorch 的入口在 [`mooncake-pg/torch/src/mooncake_backend.cpp`](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-pg/torch/src/mooncake_backend.cpp#L299-L330)。它把 c10d 的操作转入 Mooncake PG。模型专家分发用到的 [EP Buffer](/mooncake/07-expert-parallelism/03-ibgda-kernel/) 有单独的内核。

| 调用示例 | 入口做的检查与转换 | 后续工作 |
|---|---|---|
| `send` | 单一张量，取得连续布局，指定目的 rank | 进入点对点发送 |
| `recv` | 指定来源 rank，若输出不连续，准备临时目标 | 接收后按需要复制回原张量 |
| `allreduce` | 检查张量与归约选项，准备连续表示 | 发起集合操作并处理结果 |
| `alltoall` | 检查张量列表及对应尺寸，打包输入输出 | 结果按成员拆回目标 |

详见 [send、recv 和 allreduce](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-pg/torch/src/mooncake_backend.cpp#L514-L569) 及 [alltoall](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-pg/torch/src/mooncake_backend.cpp#L631-L656)。这一版的发送和接收入口显式忽略 `tag`。若应用过去靠不同 tag 区分并发消息，迁移时要单独核对匹配约定。

## 收到数据和输出可用之间

{{< trace >}}
title: "非连续接收张量何时可以读"
actors: ["调用方", "PG 绑定", "通信操作", "目标张量"]
steps:
  - from: 0
    to: 1
    label: "声明接收"
    detail: "假设目标是原张量的一片非连续视图。"
  - from: 1
    to: 2
    label: "提交到临时区"
    detail: "绑定层准备连续的接收区域，保留目标视图。"
  - from: 1
    to: 0
    label: "返回 Work"
    detail: "得到句柄不等于远端已经传完。"
  - from: 2
    to: 1
    label: "通信完成"
    detail: "本例继续走需要 copy back 的路径。"
  - from: 1
    to: 3
    label: "复制回视图"
    detail: "将连续临时缓冲的值写回调用者提供的布局。"
  - from: 3
    to: 0
    label: "按约定消费"
    detail: "确认相应完成与同步条件，再从原视图读取。"
{{< /trace >}}

这张图描述可见结果的依赖关系，实际回拷时机和等待语义取决于设备路径。

- [CPU Work](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-pg/torch/src/work_handles.cpp#L192-L205) 的 `wait` 在这里阻塞等待完成并执行必要回调。该实现没有使用传入的超时参数限制这次等待。
- [CUDA Work](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-pg/torch/src/work_handles.cpp#L247-L261) 使用事件让当前 CUDA 流依赖提交工作的流。不能仅凭主机侧 `wait` 函数返回就推断 CPU 已同步等待了所有设备工作。
- [工作句柄的回收](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-pg/torch/src/work_handles.cpp#L73-L118)另有跟踪机制。丢弃句柄不等于主动取消通信，也不能作为任意重写输入缓冲的许可。

验证一个后端时，可从两名 rank 各自贡献标量 2 与 3 的求和开始。结果均应为 5。随后再测非连续的接收目标、并发顺序及失联提示，分别检查最终值和工作状态。实际支持的设备和故障处理以[固定版本 PG 设计](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/mooncake-backend-pg.md)为准。
