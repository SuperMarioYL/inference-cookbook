---
title: "Rust-Python 互操作"
weight: 1
description: "从回显字符串跟踪 Python、PyO3 与 Tokio 之间的参数转换、等待和结果迭代。"
---

回显服务收到一段字符串，再把原文送回来。Python 处理输入和返回值，Rust 运行时负责网络收发和实例选择。先在[双进程回显实验](/dynamo/06-python-sdk/03-service-decorators/)里启动服务，再读客户端怎样发起调用。

```python
import asyncio

async def read_echo(endpoint):
    consumer = await endpoint.client()
    await asyncio.wait_for(consumer.wait_for_instances(), timeout=18)
    stream = await consumer.generate("cookbook")
    return [message.data() async for message in stream]
```

在实验的异步客户端里，把 `runtime.endpoint("cookbook.echo.generate")` 得到的端点传给 `await read_echo(endpoint)`，预期结果是 `["cookbook"]`。取得客户端之后还要等待服务实例。调用 `generate` 取到的是响应流，只有读到流结束才知道本次回显返回了几项。

## 同一个值怎样跨过绑定层

{{< trace >}}
title: "Python 在等谁"
actors: ["Python", "PyO3", "Tokio", "服务进程"]
steps:
  - from: 0
    to: 1
    label: "generate"
    detail: "Python 把字符串交给 Rust 扩展。PyO3 将 Python 对象与 Rust 代码连接起来。"
  - from: 1
    to: 2
    label: "建立异步工作"
    detail: "绑定层把工作交给 Tokio，向 Python 暴露可等待的对象。"
  - from: 2
    to: 3
    label: "调用端点"
    detail: "服务端收到消息后运行 echo，并产出一项。"
  - from: 3
    to: 2
    label: "返回字符串"
    detail: "响应可以提前进入结果通道，也可能在消费者开始等待之后抵达。"
  - from: 0
    to: 1
    label: "取下一项"
    detail: "async for 通过迭代器协议发起读取。"
  - from: 2
    to: 1
    label: "通道有值"
    detail: "绑定代码检查该项是否表示错误，并判断是否保留注解。"
  - from: 1
    to: 0
    label: "交回对象"
    detail: "默认开启注解，message.data() 在这里读出 cookbook。"
{{< /trace >}}

## FFI、事件循环与解释器锁

外部函数接口（FFI）解决一种语言如何调用另一种语言写的代码。PyO3 的 `#[pyclass]` 暴露 Rust 类型，`#[pymethods]` 暴露可从 Python 调用的方法。以 [Client 的调用分支](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/rust/lib.rs#L2104-L2136)为例，Python 参数先转成 Rust 能持有的请求值，再交给异步路由调用。这个位置可以区分参数转换失败和 RPC 失败。

在启用 GIL 的 CPython 构建里，访问 Python 对象要遵循解释器的锁与线程要求。没有必要让纯 Rust 的网络等待一直占用 Python 执行线程。Dynamo 的 [`future_into_py`](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/rust/lib.rs#L204-L226)借助异步运行时桥接等待，[取下一项的实现](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/rust/lib.rs#L2265-L2302)在需要返回带注解的 Python 对象时再进入相应的 Python 访问范围。调用 Rust 函数本身不保证自动释放 GIL。

| 想查什么 | 在哪里看 |
|---|---|
| 该不该写 await | Python 存根中是同步还是异步方法 |
| 谁拥有返回值 | Rust 结构持有的接收端，和 Python 侧的迭代器对象 |
| 为什么第一次等待成功、第二次报错 | 通道中的结果项检查、引擎错误和取消路径 |
| 改过源码却没有生效 | 实际 Python 解释器载入的扩展文件 |

## 安装包与构建产物

已安装 wheel 时，先用下面的命令核对环境。`.pyi` 供编辑器和读者查看接口，运行时还要加载编译的扩展。自行构建时对照同一 tag 的 Python 绑定目录，确认编译使用的解释器和执行示例的解释器一致。

```bash
python3 -m pip show ai-dynamo-runtime
python3 -c 'import sys, dynamo._core as c; print(sys.executable, c.__file__)'
```

继续读 [PyO3 绑定实现](/dynamo/06-python-sdk/02-pyo3-bindings/)，对照默认随机选择、指定实例和注解开关。
