---
title: "核心模块详解"
linkTitle: "核心模块详解"
weight: 3
description: >
  探索 PyTorch 核心系统：nn.Module、Optimizer 和算子分发机制
---

| 观察现象 | 由谁维护 | 从哪里查 |
| --- | --- | --- |
| self.proj 没出现在模型里 | [模块注册表](/pytorch/03-core-modules/01-module-core-mechanism/) | named_modules 与 named_parameters |
| 优化器没有更新权重 | [参数组和状态](/pytorch/03-core-modules/03-optimizer-base-class/) | param_groups 及参数的 grad |
| mm 缺少设备实现 | [算子注册表](/pytorch/03-core-modules/08-operator-registration/) | 算子 schema 和派发键 |
