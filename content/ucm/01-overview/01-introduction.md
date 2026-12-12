---
title: "从两次请求看 UCM 如何复用前缀"
description: "一份九个位置的手册换两个问题，跟踪设备副本释放、外部命中、目标块分配和后缀计算。"
weight: 1
---

第一条请求以同一份手册开头，后面的问题是“怎样安装”。引擎计算手册时产生 KV，UCM 可以把符合保存条件的完整块写到存储。第二条请求仍以这份手册开头，末尾改问“怎样卸载”。假设设备缓存已释放，手册的前两个完整块还在外部存储。引擎给它们分配目标块，UCM 读回 KV，随后只需继续计算新后缀和未覆盖的边界 token。

把手册简化成 9 个 token（模型读取的输入单位），每块装 4 个，只考虑普通的完整前缀块。第一块装位置 1–4，第二块装 5–8。最后一个手册 token 会与问题开头共用一个块。问题在这个块内已经分叉，所以第二次还要从位置 9 算起。

{{< mechanism "ucm-refill" >}}

假如第 5 个 token 就改了，即便第 6 至 9 个位置的文字仍然一样，连续匹配也只能保留第一块。想算出这次要读回多少字节，可以先看[每个位置的 KV 大小](../00-prerequisites/02-kv-cache-fundamentals.md)。

把这个流程跑通需要三方配合。调度器知道请求已有多少本地前缀，connector 负责查询外部存储和组织任务，worker 知道本次分配的块在设备上的位置。存储后端决定键是否可读取及由哪一层返回数据。[固定版本 Connector](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/integration/vllm/ucm_connector.py)

相同文本还须对应同一分词结果、模型及匹配的缓存布局。输入改动出现在前缀中间时，后续普通前缀块也会失配。只改末尾问题时，可以比较外部命中数、回填耗时和首 token 延迟。[快速开始](./03-quick-start.md) · [支持矩阵](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/docs/source/user-guide/support-matrix/support_matrix.md)
