---
title: "数学推导"
description: "推导旋转修正，构造偏差排序与输出误差不同的两项反例，并说明因果遮蔽对稀疏度分母的影响。"
weight: 3
---

文档移位同时改变了位置编码和可见的上文。先固定 Q、K 推导位置差，再考察隐藏状态变化怎样进入 K、V 偏差。

---

## RoPE 位置编码的相对位置不变性证明

在频率固定的旋转位置编码（RoPE）中，两个 token 之间的注意力分数中的位置因子只取决于相对位置差。

### 推导

设 $q_m$ 和 $k_n$ 分别是位置 $m$ 和 $n$ 的 Query 和 Key 向量。RoPE 对它们进行旋转编码：

$$
\begin{aligned}
\tilde{q}_m &= R_m \cdot q_m \\
\tilde{k}_n &= R_n \cdot k_n
\end{aligned}
$$

其中 $R_\theta$ 是旋转矩阵：

$$
R_\theta = \begin{pmatrix}
\cos\theta & -\sin\theta \\
\sin\theta & \cos\theta
\end{pmatrix}
$$

注意力分数为：

$$
\begin{aligned}
\tilde{q}_m^T \tilde{k}_n &= (R_m q_m)^T (R_n k_n) \\
&= q_m^T R_m^T R_n k_n \\
&= q_m^T R_{n-m} k_n
\end{aligned}
$$

最后一步利用了旋转矩阵的性质 $R_m^T R_n = R_{n-m}$。

这证明了注意力分数中的旋转因子只依赖两者的相对位置 $(n-m)$。

### CacheBlend 中的应用

若当前引擎保存的是已加入 RoPE 的 Key，它位于原始位置 $p_{old}$：

$$
k_{old} = R_{p_{old}} \cdot k_{base}
$$

在融合时，我们需要将其恢复到新位置 $p_{new}$。利用旋转矩阵的逆：

$$
\begin{aligned}
k_{new} &= R_{p_{new}} \cdot k_{base} \\
&= R_{p_{new}} \cdot R_{p_{old}}^{-1} \cdot k_{old} \\
&= R_{p_{new} - p_{old}} \cdot k_{old}
\end{aligned}
$$

作者原型在应用 RoPE 之前收集 `hack_kv`，因此复用时对这份原始 K 用组合后的位置直接旋转。若输入已经带旧旋转，才使用上面的差分关系。跟踪某个具体实现应从保存 K 的位置开始。[原型源码](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py)

---

## HKVD 选择的理论基础

### 问题定义

先固定同一文档位置范围和查询。
- 旧 KV Cache: $K_{old}, V_{old} \in \mathbb{R}^{n \times d}$
- 新 KV Cache: $K_{new}, V_{new} \in \mathbb{R}^{n \times d}$
- 重计算预算为 $k$ 个 token（$k \ll n$）

目标：选择 $k$ 个 token 进行重计算，使注意力输出偏差最小化。

### 形式化

设选择的 token 索引集合为 $S$，$|S| = k$。定义融合后的 KV：

$$
\begin{aligned}
K_{fused}[i] &= \begin{cases}
K_{new}[i] & \text{if } i \in S \\
K_{old}[i] & \text{otherwise}
\end{cases}
\end{aligned}
$$

V 在同样的位置取新值，其余位置沿用旧值。固定 Q 后，可以用下面的输出误差比较不同的选择集合。

$$
\min_{|S|=k} \| \text{Attention}(Q, K_{fused}, V_{fused}) - \text{Attention}(Q, K_{new}, V_{new}) \|
$$


### 选择最大偏差项的局限

[作者的原型](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L204-L217)按 V 的偏差平方和取前 k 个位置。这是用于挑候选的近似。即使固定 Q 与 K，选中偏差最大的 V 也未必让注意力输出最接近参考。

假设只有一个查询，两个位置的权重为 0.9、0.1，旧 V 均为 0，完整重算后的 V 分别为 1 和 2。完整输出是 $0.9\times1+0.1\times2=1.1$。只允许重算一个位置时有两种结果。

| 更新哪一项 | 该项的 V 偏差平方 | 融合后的输出 | 距完整输出的绝对误差 |
|---|---:|---:|---:|
| 第一项 | 1 | 0.9 | 0.2 |
| 第二项 | 4 | 0.2 | 0.9 |

最大偏差分会选第二项，第一项却能留下更小的输出误差。真实模型中 K 也会变化，权重还可能重新分配。判断近似是否有效，需要看[论文实验的层间相关性与任务质量](../02-theory/02-mathematical-foundations.md)。

## 计算稀疏度时要说明分母

对于四个位置的因果自注意力，共有 16 格，其中 6 格因未来位置被遮蔽。假设每行在可见列上均匀分配权重。取阈值 0.01，所有可见项都高于这个阈值。

- 对全部 16 格计数，含 6 个遮蔽产生的零，低于阈值的比例是 37.5%。
- 只对 10 个允许访问的位置计数，低于阈值的比例是 0%。

同一张矩阵就能得到不同的稀疏度。跨层比较要先说明阈值、掩码、层与头的聚合方式。这个比例也不能直接决定重算预算。

[CacheBlend 论文](https://arxiv.org/abs/2405.16444v3) · [RoPE 的两个保存时点](../05-algorithms/01-rope-recovery.md)
