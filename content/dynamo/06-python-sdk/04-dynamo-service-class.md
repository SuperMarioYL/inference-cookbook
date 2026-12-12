---
title: "Python 客户端、端点与服务生命周期"
weight: 4
description: "沿回显示例区分等实例、等调用、等下一项和服务退出，给出可独立复现的故障条件。"
---

沿用[回显实验](/dynamo/06-python-sdk/03-service-decorators/)里的 `echo_worker.py` 和 `echo_client.py`。服务端与客户端都创建 `cookbook.echo.generate`，但只有调用 `serve_endpoint` 的进程实际提供服务。先保留正常的 `["cookbook"]` 结果，再改变一处条件，观察在哪次等待停住。

{{< trace >}}
title: "同一个客户端中的三个等待点"
actors: ["客户端", "发现服务", "处理函数"]
steps:
  - from: 0
    to: 1
    label: "等待实例"
    detail: "客户端调用 wait_for_instances。教程用 asyncio.wait_for 限定这一步最多等待 18 秒。"
  - from: 1
    to: 0
    label: "有实例"
    detail: "两侧名称与发现模式一致时可以看到对方。"
  - from: 0
    to: 2
    label: "发起 generate"
    detail: "取得响应流后，客户端还要继续迭代。"
  - from: 2
    to: 0
    label: "交付一项"
    detail: "服务端 yield 字符串。客户端通过 data() 读取。"
  - from: 2
    to: 0
    label: "结束迭代"
    detail: "本次调用完成，worker 仍然可以服务下一次请求。"
{{< /trace >}}

## 按顺序复现

| 每次只做一件事 | 应观察什么 |
|---|---|
| 先停掉服务，启动客户端后在 18 秒内恢复同名服务 | 如果发现更新及时，等待结束后仍能继续调用 |
| 将客户端的名字暂改为 `cookbook.echo.other` | 假设没有同名其他实例，等待实例会超时 |
| 恢复原名，让服务处理函数暂时不产出任何值 | 即便找到了实例，也可能正常结束却得到空列表，原断言应失败 |
| 恢复原服务，在请求完成后再退出 | 本次结果不变，后续新客户端需要重新找到实例 |

“没有产出”的练习应维持异步生成器的类型，例如在 `yield` 前添加 `if message == "cookbook": return`。只把 `yield` 改成普通 `return` 会改变函数协议，变成另一个问题。做完练习后恢复原文件。

18 秒只限制等实例这一步。若已取得流却卡在下一项，需分别核对 handler、传输和取消。[运行时关闭](/dynamo/02-runtime-layer/03-runtime-design/)会影响整个服务，而[取消一次请求](/dynamo/02-runtime-layer/05-pipeline-architecture/)只针对相应调用及关联的子调用。

[服务端生命周期](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/examples/custom_backend/hello_world/hello_world.py) · [客户端消费流](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/examples/custom_backend/hello_world/client.py) · [运行时端点](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/runtime/src/component/endpoint.rs)
