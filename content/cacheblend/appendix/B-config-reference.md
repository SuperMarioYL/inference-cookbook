---
title: "把参数交给正确的组件"
description: "分清缓存服务、推理插件和原型字典分别接受哪些参数，并用运行记录检验实际生效范围。"
weight: 2
---

先判断字段由谁读取。在研究原型里可以直接检查模型字典。多进程服务则要分别核对服务启动参数和推理插件是否生效。

|配置位置|参数|作用|
|---|---|---|
|LMCache 多进程服务|`--engine-type blend`|启用非前缀匹配和读取模块|
|LMCache 多进程服务|`--l1-size-gb`|用于一级缓存的容量，单位 GB|
|LMCache 多进程服务|`--supported-transfer-mode`|Blend 支持 `lmcache_driven` 或 `auto`|
|论文原型|`check_layers`、`recomp_ratio`|模型在哪里评估偏差，以及从候选位置中重算多大比例|
|论文原型|`suffix_len`|实际保护的尾部位置数，由调用方传入，原型演示脚本传 1|

## 如何确认参数生效

| 运行位置 | 可以检查的证据 |
|---|---|
| 缓存服务 | 实际启动参数、引擎类型、已登记区间和读取记录 |
| 推理端 | 插件与 connector 的加载记录，目标块与本次重算的对应关系 |
| 研究原型 | `cache_fuse_metadata` 的实际字段，最终 token 长度、筛选数和合并后的索引 |

先读[后缀长度的反例](../04-implementation/06-xformers-backend.md)。只有确认传入的数字和问题边界一致，才可把后缀长度解释为完整问题的 token 数。

研究原型通过 `cache_fuse_metadata` 在模型内部传递控制状态。LMCache 的进程内示例有自己的配置，例如 `LMCACHE_ENABLE_BLENDING`。多进程部署用服务参数和推理侧插件接入。[原型检查与筛选](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py) · [LMCache 当前配置](https://github.com/LMCache/LMCache/blob/v0.5.7.post1/docs/source/kv_cache_optimizations/cacheblend.rst) · [历史进程内配置](https://github.com/LMCache/LMCache/blob/v0.5.7.post1/docs/source/legacy/kv_cache_optimizations/blending.rst)
