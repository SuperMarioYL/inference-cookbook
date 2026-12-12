---
title: "阅读指南"
description: "按张量、训练、编译和分布式四条路线阅读，每条路线都有可验证的结果。"
weight: 1
---

## 从一个公开接口追到实现

| 路线 | 建议顺序 | 亲手核对 |
| --- | --- | --- |
| 张量和算子 | [张量视图](/pytorch/01-introduction/01-tensor-basics-tutorial/) → [TensorImpl](/pytorch/02-fundamentals/01-tensorimpl-deep-dive/) → [Dispatcher](/pytorch/03-core-modules/07-dispatcher-core/) | 转置后用 [1,0] 找回 2 |
| 训练 | [模块](/pytorch/01-introduction/03-nn-module-tutorial/) → [计算图](/pytorch/02-fundamentals/05-computational-graph/) → [优化器](/pytorch/01-introduction/04-optimizer-tutorial/) | w 从 2 变到 1.6 |
| 编译推理 | [捕获实验](/pytorch/05-advanced-topics/01-compiler-stack-overview/) → [FX](/pytorch/05-advanced-topics/02-fx-tutorial/) → [guard](/pytorch/05-advanced-topics/06-guard-mechanism/) → [Inductor](/pytorch/05-advanced-topics/07-inductor-overview/) | 4、8、4 三次调用累计捕获 1、2、2 |
| 分布式与显存 | [集合通信](/pytorch/05-advanced-topics/09-distributed-overview/) → [分片](/pytorch/05-advanced-topics/10-ddp-fsdp/) → [显存](/pytorch/05-advanced-topics/11-cuda-memory-tutorial/) | 两个 CPU 进程得到相同的 1.5 |

### 部署前是否需要导出

需要部署导出模型时，`torch.export.export` 会生成带输入约束的 `ExportedProgram`。运行时遇到不支持的 Python 代码，`torch.compile` 可以选择 graph break，而导出需要满足导出接口对整图的要求。[2.15 导出文档](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html)
