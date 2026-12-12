---
title: "Python API"
linkTitle: "Python API"
weight: 4
description: >
  API 参考、Autograd 集成与模块层
---

| 已有的数据 | 先核对 | 可执行例子 |
| --- | --- | --- |
| 等长 Q、K、V | [三个独立张量](/flashattention/04-python-api/01-api-reference/) | [前向数值检查](/flashattention/00-overview/03-quick-start/) |
| 已合并的投影 | [打包轴和头数](/flashattention/04-python-api/01-api-reference/) | [自注意力模块](/flashattention/04-python-api/03-modules-and-layers/) |
| 序列长短不同 | [累计偏移](/flashattention/04-python-api/01-api-reference/) | [三条序列拼接](/flashattention/07-usage-tutorial/01-basic-usage/) |
| 已经缓存历史 KV | [旧长度和页表](/flashattention/06-advanced-features/02-kv-cache-inference/) | [逐步追加](/flashattention/07-usage-tutorial/03-inference-optimization/) |

这里以 FA2 的公开函数为主。FA3、FA4 的同名函数需另查[分代架构](/flashattention/00-overview/02-architecture-overview/)。
