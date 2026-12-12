---
title: "使用教程"
linkTitle: "使用教程"
weight: 7
description: >
  基础用法、训练集成、推理优化与性能测试
---

| 准备做什么 | 先检查什么 | 入口 |
| --- | --- | --- |
| 处理变长输入 | 三条序列的边界是否为 0、3、4、6 | [基础用法](/flashattention/07-usage-tutorial/01-basic-usage/) |
| 训练两个 Block | 残差合并位置和梯度是否有限 | [训练集成](/flashattention/07-usage-tutorial/02-training-integration/) |
| 追加一个 token | 长度和新写入的 K、V | [推理优化](/flashattention/07-usage-tutorial/03-inference-optimization/) |
| 报告吞吐 | 可见位置数和设备计时范围 | [性能测试](/flashattention/07-usage-tutorial/04-benchmarking/) |
