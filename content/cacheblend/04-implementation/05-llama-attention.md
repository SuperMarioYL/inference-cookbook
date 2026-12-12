---
title: "LLaMA Attention 实现"
description: "对照收集与融合的两次调用，查清旋转前的 K、完整位置 org_pos 与压紧后 positions 的用途。"
weight: 5
---

收集旧文档时，模型必须给当前请求做注意力，同时为未来的换序留下一份可以重新定位的 K。在[原型的 LlamaAttention.forward](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L168-L186) 中，可以通过 `clone` 和 `rotary_emb` 的顺序判断留下了哪份 K。

## 两次调用共用哪份数据

{{< trace >}}
title: "第一次收集，第二次按新位置旋转"
actors: ["脚本", "注意力层", "旋转算子", "后端"]
steps:
  - from: 0
    to: 1
    label: "收集单独的手册"
    detail: "打开 collect。投影后按查询宽度和 KV 宽度拆成 Q、K、V。"
  - from: 1
    to: 0
    label: "留下原始 K、V"
    detail: "层对象先用 clone 保存独立副本。脚本在此次生成结束后读取副本。"
  - from: 1
    to: 2
    label: "本次的 Q、K"
    detail: "单独输入手册时，照常按本次位置旋转，V 不参与旋转。"
  - from: 1
    to: 3
    label: "完成这次计算"
    detail: "原始副本仍保存在层对象上。脚本按片段顺序拼接。"
  - from: 0
    to: 1
    label: "组合输入，开启检查"
    detail: "第二次调用时，旧 K 对应完整序列，当前工作输入可能已经缩短。"
  - from: 1
    to: 2
    label: "用 org_pos 旋转旧 K"
    detail: "提供占位查询，只取旋转后的旧 K。org_pos 保存组合输入筛选前的完整位置。"
  - from: 1
    to: 3
    label: "交付新旧两组值"
    detail: "新 Q、K 用当前 positions 做旋转，再把投影结果与旧值交给后端处理。"
{{< /trace >}}

## 用代码确认保存点

下面摘取两处关键语句，中间的分支、投影和后端计算省略。`collect` 分支保存了两份副本，后续调用不能把原始 K 当成带有旧角度的 K。

```python
if cache_fuse_metadata["collect"]:
    self.hack_kv = [k.clone(), v.clone()]
q, k = self.rotary_emb(positions, q, k)
```

融合时，在 `status` 为 1 或 2 的路径里，旧 K 的处理发生在当前 Q、K 的旋转之前。

```python
_, old_kv[0] = self.rotary_emb(
    cache_fuse_metadata["org_pos"],
    cache_fuse_metadata["fake_q"],
    old_kv[0],
)
```

`org_pos` 中的“原”指组合输入**缩短之前**，例如完整下标 0 到 4。当前 `positions` 在后续层可能只剩 1、4。若对旧 K 也只传这两个位置，完整缓存的行就没有一一对应的位置。

[两种保存方式的角度图](../05-algorithms/01-rope-recovery.md) · [xFormers 怎样选择和写回](./06-xformers-backend.md)
