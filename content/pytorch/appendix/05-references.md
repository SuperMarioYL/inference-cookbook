---
title: "参考资源"
description: "区分 PyTorch 2.15 公开接口、源码定义与构建目录生成物的检索入口。"
weight: 5
---

| 查什么 | 入口 |
|---|---|
| 安装要求、2.15 新功能和兼容变化 | [发布说明](https://pytorch.org/blog/pytorch-2-15-release-blog/)与[源码构建说明](https://github.com/pytorch/pytorch/blob/v2.15.0/README.md#from-source) |
| 精确定位函数、类型或模板 | [v2.15.0 源码树](https://github.com/pytorch/pytorch/tree/v2.15.0)与[本站源码地图](/pytorch/appendix/04-code-map/) |
| 查询公开接口的参数、返回值、dtype 与设备范围 | [2.15 API 文档](https://docs.pytorch.org/docs/2.15/) |
| 查编译边界、动态形状和调试日志 | [torch.compiler](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler.html) |
| 按设备核对混合精度与多卡行为 | [AMP](https://docs.pytorch.org/docs/2.15/amp.html)、[进程组](https://docs.pytorch.org/docs/2.15/distributed.html)、[FSDP2](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html) |

以 `torch.add` 为例，先查[公开签名](https://docs.pytorch.org/docs/2.15/generated/torch.add.html)，再在 [native_functions.yaml](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/native_functions.yaml) 中找 `add.Tensor`。本地编译后，在实际构建目录执行 `rg -F 'add.Tensor'`，可继续对照生成的注册文件。若使用 wheel，直接从[本机分发表](/pytorch/04-code-walkthrough/02-dispatch-codepath-debug/)开始。
