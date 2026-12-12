---
title: "从安装到第一次算子调用"
linkTitle: "从安装到第一次算子调用"
weight: -10
sidebar:
  order: -10
description: >
  快速了解 PyTorch 源码架构、开发环境搭建和核心概念
---

只运行示例，先用 [CPU 计算](/pytorch/00-overview/02-build-and-dev-env/) 检查 wheel 和解释器。希望逐个算子跟踪，直接看[两个张量相加](/pytorch/00-overview/01-architecture-overview/)。研究编译后为什么会复用已有图，可从[三次调用实验](/pytorch/05-advanced-topics/01-compiler-stack-overview/) 开始。

只有修改原生内核或绑定时才需要按[源码构建步骤](/pytorch/00-overview/02-build-and-dev-env/)准备编译工具链。源码阅读基线是 v2.15.0。
