---
title: "数据结构"
description: "按写入者和读取者跟踪作者原型中的层内副本、按层缓存和本次请求的检查字段。"
weight: 2
---

先找数据的主人。某一层的注意力对象临时保存 `hack_kv`，脚本把各片段的值拼成按层排列的 `old_kvs` 交给模型。模型循环与后端通过 `cache_fuse_metadata` 共享这次前向的控制字段和筛选结果。

{{< stateboard >}}
title: "一份缓存怎样从收集进入融合"
rows: ["阶段", "collect", "check", "数据位置"]
steps:
  - title: "逐段收集"
    detail: "每次前向，层内对象保存旋转之前的 K 和当前 V 的副本。"
    cells: [["逐片段", "组合输入", "完整对照"], ["开", "·", "·"], ["关", "·", "·"], ["层内副本", "·", "·"]]
    focus: [[1, 0], [3, 0]]
  - title: "使用组合缓存"
    detail: "脚本按层拼接旧张量，模型把该层旧值交给后端。检查层产生索引。"
    cells: [["逐片段", "组合输入", "完整对照"], ["开", "关", "·"], ["关", "开", "·"], ["层内副本", "按层旧值", "·"]]
    focus: [[2, 1], [3, 1]]
  - title: "重新完整计算"
    detail: "两项开关都关闭，普通前向不使用检查层选出来的工作集。"
    cells: [["逐片段", "组合输入", "完整对照"], ["开", "关", "关"], ["关", "开", "关"], ["层内副本", "按层旧值", "完整计算"]]
    focus: [[1, 2], [2, 2]]
{{< /stateboard >}}

## 按创建和使用时机读字段

| 字段 | 谁写 | 谁读、读到什么 |
|---|---|---|
| `check_layers` | 模型初始化 | 层循环按零起点索引判断。默认 `[1]` 对应第二个解码层 |
| `recomp_ratio` | 模型配置，初值 0.16 | 后端乘以候选长度取整，得到文档名额 |
| `suffix_len` | 调用脚本在检查前赋值 | 末尾多少位置直接保留。演示脚本传 1，[不能直接解释成整个问题](./06-xformers-backend.md) |
| `org_pos` | 模型进入融合预填充时 | 完整组合序列的位置，用于旋转旧 K |
| `fake_q` | 首次需要旋转旧 K 的注意力层 | 为双输入旋转接口提供形状匹配的占位查询，其输出不进入注意力 |
| `imp_indices` | 检查层后端 | 选中的文档位置加必留后缀。用于裁剪残差、位置和更新旧缓存 |
| `attn_bias` | 检查层后端 | 后续计算使用的右下对齐偏置 |

[模型初始化](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L300-L312)和[前向准备](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L330-L345)有不同的执行时机。调试时先在检查前确认上次的索引已经清空，再到[后端赋值点](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L204-L222)看本次结果。

以 A、B、C、D、Q 五个位置为例，若要得到 1、4 这一组索引，需要显式使用教学比例 0.25 和单位置后缀。默认 0.16 乘四再取整为零。沿[三种前向的状态表](./03-state-machine.md)看这组值能用多久。
