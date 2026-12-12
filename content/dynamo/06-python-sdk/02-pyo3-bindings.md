---
title: "PyO3 绑定实现"
weight: 2
description: "从回显请求跟踪 generate、异步迭代和带注解的响应项，核对 Dynamo 1.6.2 的 Python 与 Rust 接口。"
---

假设你已经运行了[两个进程的回显服务](/dynamo/06-python-sdk/03-service-decorators/)。客户端有两次看上去相似的等待。`await client.generate(...)` 得到整条响应流，`async for` 在这条流上一次等一项。为什么不能去掉第一个 `await`？沿 Dynamo 1.6.2 的 Python 存根与 PyO3 绑定各读一遍就能回答。

## 从 Python 可见接口反查绑定

在回显示例的客户端函数内，对同一个 `runtime` 可以这样写。默认请求会返回带注解的项，普通回显文本从 `data()` 读取。

```python
async def read_once(runtime):
    endpoint = runtime.endpoint("cookbook.echo.generate")
    client = await endpoint.client()
    await client.wait_for_instances()
    stream = await client.generate("cookbook")
    return [item.data() async for item in stream]
```

函数体第一行取得逻辑端点。客户端等待的是该端点下的可用实例。`generate` 的返回契约写成 `async def ... -> AsyncIterator[...]`，箭头后面描述的是**等待调用完成之后**得到的对象。把 `client.generate(...)` 直接交给 `async for`，就把等待中的调用当成了结果流。[端点存根](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/src/dynamo/_core.pyi#L89-L98) · [Client 的签名](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/src/dynamo/_core.pyi#L295-L401) · [同版本客户端](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/examples/custom_backend/hello_world/client.py#L23-L41)

{{< trace >}}
title: "先取得流，再取下一项"
actors: ["Python", "绑定层", "工作进程"]
steps:
  - from: 0
    to: 1
    label: "await generate"
    detail: "客户端发起一次调用。绑定层选择一个可用实例，建立异步响应通道。"
  - from: 1
    to: 2
    label: "发送 cookbook"
    detail: "回显处理函数收到这个字符串。这里是内部端点调用，不经过 HTTP 聊天接口。"
  - from: 1
    to: 0
    label: "返回迭代器"
    detail: "客户端拿到 AsyncResponseStream。此时还没有从迭代器取出任何数据。"
  - from: 0
    to: 1
    label: "等待下一项"
    detail: "async for 调用 __anext__。如果响应已经在队列里，可以立即取走。"
  - from: 2
    to: 1
    label: "回显一项"
    detail: "这个顺序展示消费者先等待的情况。生产者也可能更早把值放入队列。"
  - from: 1
    to: 0
    label: "读取 data()"
    detail: "默认的带注解对象包含回显的字符串。"
  - from: 1
    to: 0
    label: "迭代结束"
    detail: "队列已关闭且已读空，下一次取值触发 StopAsyncIteration。"
{{< /trace >}}

## 同一条调用在 Rust 里经过哪里

1. [`Client::generate`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/rust/lib.rs#L2058-L2068) 在该版本的通用 Python 端点客户端里转到 `random`。这条调用本身不能证明启用了面向 LLM 的 KV 路由。
2. [`random`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/rust/lib.rs#L2104-L2136) 将请求转换为 Rust 值，准备请求上下文与有界通道。路由调用返回流后，后台任务 `process_stream` 持续送入结果。Python 获取持有接收端的对象，无需把所有输出收集成列表再返回。
3. [`AsyncResponseStream`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/rust/lib.rs#L2249-L2303) 用 PyO3 暴露 `__aiter__` 和 `__anext__`。前者返回迭代器自身，后者等待通道并先检查响应错误。默认包装为 `Annotated`。显式设置 `annotated=False` 后，有数据的项直接返回载荷，没有数据的项跳过，此时不再调用 `data()`。

| 调用方式 | 谁选择实例 | 等待后得到什么 |
|---|---|---|
| `generate(request)` | 此版通用客户端默认走随机选择 | 可异步迭代的响应流 |
| `random(request)` | 客户端随机选择 | 响应流，不需要再拆出一个 ID |
| `round_robin(request)` | 按轮次选择 | 响应流 |
| `direct(request, instance_id)` | 调用者指定可见实例 | 响应流 |

## 将一次异常定位到正确的等待点

`wait_for_instances()` 未返回时，先核对两端全名、命名空间及发现目录。若已取得迭代器却收不到第一项，要看 handler 有没有 `yield`、请求通道和返回任务是否正常。循环在读取第二项时报错，则保存已收到的内容和异常，不能因为第一次 `await` 成功就认定请求完整。

在安装好运行时的 Linux 环境中，用 `python3 -c "import dynamo._core as c; print(c.__file__)"` 可确认加载的扩展。存根是阅读接口的入口，实际执行依赖动态库。如果本机行为不同，先核对包版本和载入路径，再对照 [Rust 扩展入口](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/rust/lib.rs)。
