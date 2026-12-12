---
title: "CUDA 内核解析"
linkTitle: "CUDA 内核解析"
weight: 3
description: >
  GPU 编程基础与 Hopper/Ampere 内核实现
---

第一次接触 GPU，可以先看[线程块和双缓冲](/flashattention/03-cuda-kernel/01-gpu-programming-basics/)。再从 [SM90 共享内存布局](/flashattention/03-cuda-kernel/02-kernel-architecture-sm90/) 出发，分别读取[前向重叠](/flashattention/03-cuda-kernel/03-forward-kernel-impl/)与[反向回写](/flashattention/03-cuda-kernel/04-backward-kernel-impl/)。

[SM80 对比](/flashattention/03-cuda-kernel/05-kernel-sm80/) 需要同时看架构和实现目录。`csrc/flash_attn/src/` 与 `hopper/` 有各自的调用入口。若需要查 Blackwell 上的 CuTeDSL，转到[分代架构](/flashattention/00-overview/02-architecture-overview/)。
