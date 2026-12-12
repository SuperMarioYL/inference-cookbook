---
title: "Rust 异步编程基础"
weight: 1
description: "从一次网络等待理解 Pending、唤醒和再次 poll，辨认阻塞代码占用执行线程的情况。"
---

A 请求在等网络返回，B 请求已经可以继续执行。若处理 A 的线程同步阻塞，B 只能等线程空出来或由别的线程接手。异步程序让 A 在等待时返回控制权，执行器有机会推进 B。

## Future 与 Poll 机制

Rust 的异步函数返回一个 `Future`。执行器调用 `poll` 时才开始推进这段异步代码。以下摘出核心接口。

```rust
pub trait Future {
    type Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output>;
}

pub enum Poll<T> {
    Ready(T),    // 计算完成，返回结果
    Pending,     // 计算未完成，需要稍后再试
}
```

这个签名说明 `poll` 有两类结果。`Pending` 表示此次还拿不到值，任务需要安排以后再次被检查。`Ready(value)` 表示已经取得结果。`.await` 让调用方用接近顺序代码的方式表达这些挂起点。

{{< trace >}}
title: "一个等待 I/O 的 Future 如何再被 poll"
actors: ["执行器", "任务 A", "网络", "任务 B"]
steps:
  - from: 0
    to: 1
    label: "首次 poll"
    detail: "执行器提供上下文，其中的 waker 可以让任务再次进入可调度状态。"
  - from: 1
    to: 2
    label: "登记等待"
    detail: "输入还没到，A 对应的异步操作安排就绪通知。"
  - from: 1
    to: 0
    label: "返回 Pending"
    detail: "本次 poll 结束。等待网络不必一直占住这条线程。"
  - from: 0
    to: 3
    label: "推进 B"
    detail: "按单线程例子，此时 B 在执行。"
  - from: 2
    to: 0
    label: "唤醒 A"
    detail: "数据到来，A 变为可调度。执行器未必立即切回。"
  - from: 0
    to: 1
    label: "再次 poll"
    detail: "执行器重新检查 A。这次假设已经能取到所需数据。"
  - from: 1
    to: 0
    label: "返回 Ready"
    detail: "若条件还不满足，也可能再次挂起。"
{{< /trace >}}

## 两个等待点意味着什么

在下面这段 Rust 示意代码里，`read_head` 和 `read_body` 是两种异步操作，错误类型一致。任一 Future 如果已经就绪，当前任务可以直接向下执行。

```rust
let head = read_head().await?;
let body = read_body(head).await?;
```

第一行出错会提前返回。第一行成功只说明已经拿到头部，正文仍可能迟迟不来。相似地，Python 端能拿到 [Dynamo 响应流](/dynamo/06-python-sdk/02-pyo3-bindings/)也不代表流里已经有第一项。

## 为什么还是会阻塞

在一次 poll 内做长时间同步计算或阻塞读，其他任务就失去了这段调度机会。对于确实不能异步化的阻塞操作，可交给专门的阻塞线程池，异步调用方等待任务句柄。多线程调度器还可把尚未执行的就绪任务分派给空闲线程，已运行的同步代码不会因此自动暂停。

Dynamo 的[双层运行时](/dynamo/02-runtime-layer/03-runtime-design/)另外区分主执行器和后台执行器。查看 [v1.6.2 的 Runtime](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/runtime.rs#L48-L109)，先确认等待的任务属于哪一侧，再检查相应线程的工作。
