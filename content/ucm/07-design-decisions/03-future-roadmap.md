---
title: "从发布记录跟踪 UCM 的演进"
description: "按 UCM、引擎、模型和特性拆开版本信息，明确升级需要重新验证的路径。"
weight: 3
---

判断新引擎版本能否接入，从两份资料开始。发布说明给出已打包的运行时、wheel 和具体修复，模型支持矩阵给出前缀缓存与增强特性的适用范围。前者回答“能装哪套环境”，后者回答“这一功能适用于哪种模型、哪一版引擎”。[v0.9.1 发布说明](https://github.com/ModelEngine-Group/unified-cache-management/releases/tag/v0.9.1) · [支持矩阵](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/docs/source/user-guide/support-matrix/support_matrix.md)

## 读表时先分开两列版本

| UCM 发布 | 对应的引擎版本 | 关注的能力 | 应做的复核 |
|---|---|---|---|
| 0.9.1 | vLLM 0.30.0 | 普通前缀缓存、具体混合模型修复 | 核对 wheel、芯片及[两种加载问题](../04-vllm-integration/05-patch-anatomy.md) |
| 0.9.1 | vLLM 0.11.0 | GsaOnDevice、ReRoPE | 分别查方法对应的设备和模型，做完整注意力对照 |
| 0.9.1 | vLLM 0.9.2 | UCM 的 CacheBlend | 核对 CUDA 条件、换序输入、实际重算范围 |

`v0.9.1` 针对 v0.30.0 引擎补充了 MiniMax-M3.1-Flash 在 H100 上的验证，并修复两类 GLM5.3 加载问题。要评估下一次升级，先重做冷启动、同前缀外部命中和输出正确性，再用实际模型验证多 rank 或混合布局。

做升级记录时，把发布说明中的支持状态与本机复测分两列。没有在目标机器上验证过的组合，保留为“未实测”。对比新旧版本时使用同一模板、模型与测试请求，避免把输入变化误当成回归。
