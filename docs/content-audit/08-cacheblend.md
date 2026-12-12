# CacheBlend 文章与配图审查

[返回修订总览](README.md) · 修订 47 页，含原 P0 7 页 · 现有 3 张 Mermaid、31 张 SVG，共 123 个 SVG 步骤。

让读者先看到手册 M 前面插入 R 后，隐藏状态为什么变化。再用四个文档位置 A、B、C、D 与后缀 Q 跟踪选择、压紧和写回。论文、作者原型 55ad026 和 LMCache v0.5.7.post1 分开描述，原型脚本中的特殊写法不推广到其他实现。

**初读顺序**　[检索增强问答中的重复计算](#p11) → [同一份手册换了位置，KV 还能用吗？](#p12) → [高偏差 token 与选择性重计算](#p14) → [旧 K 在新位置怎样应用 RoPE](#p30) → [HKVD 选择算法](#p31) → [KV 融合算法](#p32)

**深入阅读**　[项目结构](#p23) → [状态机](#p25) → [LLaMA 模型实现](#p26) → [LLaMA Attention 实现](#p27) → [xFormers 后端](#p28) → [部署 CacheBlend 或复现论文原型](#p39)

**本栏目录**　[栏目入口](#p01) · [阅读指南](#p03) · [前置知识](#p05) · [检索文档为什么难以复用](#p10) · [偏差与选择性重计算](#p13) · [论文的缓存与加载设计](#p17) · [论文原型的源码实现](#p22) · [位置、偏差和融合](#p29) · [实验条件与结果](#p33) · [部署与适用条件](#p36) · [配置、源码与评测索引](#p40)

**原 P0 对照**　[LLM 推理流程](#p08) · [Loading Controller](#p19) · [Pipeline 优化](#p21) · [状态机](#p25) · [xFormers 后端](#p28) · [HKVD 选择算法](#p31) · [KV 融合算法](#p32)

以下记录保留修订前的标题、问题与原图编号，供逐项核对。每页的“修订稿”链接打开当前正文，行号和图源回到审查时的提交。字号是旧图在桌面和手机正文栏的估算中位数，单位为 px。原图合并、改画或改成表格后不再沿用旧编号。参见[复核方法](README.md#checks)。

<a id="p01"></a>

## 01　CacheBlend

**修订稿**　[CacheBlend](../../content/cacheblend/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**手册没变，为什么缓存也可能失效？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/_index.md#L8) 的位置变化足够引起好奇，[L10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/_index.md#L10) 同时抛出原型提交与 LMCache 版本，读者还没看到两者区别。
- **改法**　保留手册故事，先链接标量算例，再以两行文字区分复现论文和部署服务。
- **验收**　能用“前面多了一段话”解释为什么要重新检查历史。　同读 [同一份手册换了位置，KV 还能用吗？](#p12)

<a id="p02"></a>

### 02　CacheBlend 阅读指南

**修订稿**　[CacheBlend 阅读指南](../../content/cacheblend/README.md) · 正文与表格

原审查 P2 · 导读 · 选读与导航

**我想查算法，应该进哪个仓库？**

- **现状**　[L5–7](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/README.md#L5-L7) 与栏目首页高度重合，实际价值在从选择追到写回。
- **改法**　压成按目的查找的源码入口表，入口分别写明研究原型与工程实现，沿用总览链接，无需图。
- **验收**　从候选选择能直接走到同一版本的写回函数。　同读 [CacheBlend 的论文、原型与工程实现](#p04)

<a id="p03"></a>

## 03　阅读指南

**修订稿**　[阅读指南](../../content/cacheblend/00-overview/_index.md) · 文字导航

原审查 P3 · 章节入口 · 选读与导航

**三份导读该从哪一份开始？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-overview/_index.md#L9) 与栏目首页、下级总览都让人重复选择。
- **改法**　目录页只保留“先看一个换序例子”的短引和总览链接。
- **验收**　从目录一次跳转即可进入问题定义。　同读 [CacheBlend 的论文、原型与工程实现](#p04)

<a id="p04"></a>

### 04　CacheBlend 的论文、原型与工程实现

**修订稿**　[CacheBlend 的论文、原型与工程实现](../../content/cacheblend/00-overview/overview.md) · 正文与表格

原审查 P1 · 导读 · 选读与导航

**文中所说的跨块注意力是哪一种？**

- **现状**　[L16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-overview/overview.md#L16) 才把同序列文档依赖与编码器、解码器交叉注意力分开，此前已有三条源码路线。
- **改法**　把术语辨析前置，用两行示例写出 R、M、问题的次序。表按读论文、跟原型、接服务列各自能看到的结果。
- **验收**　可指出 R、M 属于同一条因果序列，并选择正确的实现入口。　同读 [原型和 LMCache 的源码入口](#p41)

<a id="p05"></a>

## 05　前置知识

**修订稿**　[前置知识](../../content/cacheblend/00-prerequisites/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**读完基础章应该能预测什么？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/_index.md#L8) 给出三个概念，却没有区分必读与可略过的架构细节。
- **改法**　列能否圈出可见位置、算出缓存大小、辨认首个输出三道自测，直接链接对应段落，不再画目录图。
- **验收**　答得出三问的读者可直接进入手册例子。　同读 [同一份手册换了位置，KV 还能用吗？](#p12)

<a id="p06"></a>

### 06　Transformer 架构详解

**修订稿**　[Transformer 架构详解](../../content/cacheblend/00-prerequisites/01-transformer-architecture.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 理解注意力

**手册前插入材料后，哪一层的信息开始不同？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L6) 提出的跨段依赖在 [L25–392](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L25-L392) 被完整架构枚举打断。[L419](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L419) 的相对位置结论易让人误以为旋转能消除上文差异。
- **改法**　先用两层因果块走一遍 M 读取 R 的过程，再解释固定 Q、K 的旋转性质。FFN、归一化、架构谱系转基础参考，链接问题定义的标量例子。
- **验收**　能区分位置编码的影响和上一层已经改变的隐藏状态。　同读 [同一份手册换了位置，KV 还能用吗？](#p12)

- **图 06.01 · P1 修改**　1.2 整体架构（Mermaid · graph · [L25–34](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L25-L34) · 6.6 / 3 px）<br>
  输入端统一写加位置编码，后文示例却在注意力内旋转 Q、K。限定此图为加法位置编码示意，或沿用本栏模型，把旋转标入各层，输出端分 logits 与采样。
- **图 06.02 · P2 合并**　2.1 两种主流架构（Mermaid · graph · [L42–52](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L42-L52) · 16 / 14.19 px）<br>
  左边画交叉注意力，右边仅一个方框，难以看出 Q 和 KV 的来源。并入注意力篇的两种依赖图，对比编码器输出与同序列早先的 R，标出 M 的查询。
- **图 06.03 · P2 修改**　3.1 Block 结构（Pre-LN 版本）（Mermaid · graph · [L77–90](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L77-L90) · 5.6 / 2.55 px）<br>
  Pre-LN 结构完整，但和缓存复用的关系不明显。保留两条残差支路，突出自注意力读取 R 的边，沿本层输出追到下层 K、V 投影。
- **图 06.04 · P2 重绘**　4.2 多头注意力（Mermaid · graph · [L150–180](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L150-L180) · 6.84 / 3.11 px）<br>
  把各头的计算全部展开后，拼接的维度关系很难跟踪。用四维输入、两头各两维画分拆和拼回，固定第三个 token 的查询，历史 K、V 分色并附文字。
- **图 06.05 · P1 重绘**　4.4 Grouped Query Attention (GQA)（Mermaid · graph · [L231–252](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L231-L252) · 14.99 / 6.82 px）<br>
  32、8、1 只在方框中罗列，无法读出共享方式。固定八个 Q 头，三行分别连接八、二、一个 KV 头，用括号圈每组查询并标缓存比例。
- **图 06.06 · P2 删除**　5.2 FFN 的作用（Mermaid · graph · [L282–289](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L282-L289) · 16 / 16 px）<br>
  “特征变换→非线性映射→知识存储”把作用说成执行顺序。用一行逐位置升维、激活、降维表达真实操作，指出这一层没有直接读取另一段文档。
- **图 06.07 · P2 合并**　6.1 Pre-LN vs Post-LN（Mermaid · graph · [L300–315](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L300-L315) · 6.86 / 3.12 px）<br>
  两张近似结构与前面的残差图重复，和换序主线关系弱。与解码块图共用 x 与相加点，只标出归一化移动的位置，放入进阶旁注。
- **图 06.08 · P2 合并**　7.1 残差连接的重要性（Mermaid · graph · [L349–357](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L349-L357) · 16 / 16 px）<br>
  残差加法单独再画一次，没有说明筛选后哪些行可以相加。在解码块图用两条等长行举例，再指向检查层按同一索引裁剪残差的实例。
- **图 06.09 · P2 修改**　8.2 位置编码的演进（Mermaid · graph · [L384–392](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/01-transformer-architecture.md#L384-L392) · 8.51 / 3.87 px）<br>
  演进箭头容易被读成必须依次经过的处理步骤。换为编码方式、施加对象、移动文档后要改什么的表，在旋转一行链接 RoPE 恢复。

<a id="p07"></a>

### 07　注意力机制深度解析

**修订稿**　[注意力机制深度解析](../../content/cacheblend/00-prerequisites/02-attention-mechanism.md) · 2 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 理解注意力

**哪些历史列可以被当前查询读取？**

- **现状**　[L103–148](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L103-L148) 对两种 cross-attention 的区别主要靠文字。[L270–287](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L270-L287) 的稀疏比例缺条件，也不能直接推出重算位置。
- **改法**　从一个具体加权输出切入，再比较同序列与跨序列，最后用两个压紧的查询演示掩码。稀疏性和 V 偏差分别给出证据。
- **验收**　能算出三个权重，且在换序后圈出 M 新看到的 R。　同读 [算法设计](#p16)

- **图 07.01 · P1 修改**　1.2 计算步骤分解 · 第三个词怎样读前面三个位置（状态 SVG · [L21–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L21-L46) · 3 步 · 17.91 / 15.11 px）<br>
  首帧没有实际分数，末帧停在符号表达式。增加 0、0、ln 2 一行，取 V 为 2、4、6，用四分之一、四分之一、二分之一得到 4.5，保留中间项。
- **图 07.02 · P2 合并**　2.1 Self-Attention（自注意力）（Mermaid · graph · [L88–99](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L88-L99) · 12.66 / 5.76 px）<br>
  从 X 分三支不能直接说明“自”的含义。与下图共用同一版式，左边只画一条序列取出 Q、K、V，再标因果边界与段落分界。
- **图 07.03 · P2 修改**　2.2 Cross-Attention（交叉注意力）（Mermaid · graph · [L107–118](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L107-L118) · 11.54 / 5.25 px）<br>
  两路输入有区分，但和下节同名概念相邻，容易错认模型结构。右边用解码输入产生 Q、编码输出产生 K/V，标题标明编码器与解码器场景，和左边直接对读。
- **图 07.04 · P2 保留**　2.3 CacheBlend 中的 Cross-Attention · 把检索结果放到手册之前（状态 SVG · [L126–148](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L126-L148) · 3 步 · 17.91 / 15.11 px）<br>
  已经用 M2 说明新增上下文，位置变化与可见列之间仍需来回对照。固定 M2 查询列色，在插入后用括线标出新增 R1、R2，保留 M1、M2 自身可见的记号。
- **图 07.05 · P2 合并**　3.1 为什么需要因果掩码？（文本示意 · [L160–168](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L160-L168)）<br>
  逐行列出可见词，随后又列同一掩码矩阵，需要读者自行转换。与下一图共用 A 至 D 四个位置，突出 C 对应行并标前三列可见。
- **图 07.06 · P2 修改**　3.2 掩码矩阵（文本示意 · [L174–180](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L174-L180)）<br>
  0 与负无穷表示加性偏置，初学者可能把 0 读成最终权重。固定 C 的四个分数，先加偏置，再归一化，标出 D 的概率这时才变为 0。
- **图 07.07 · P1 修改**　3.4 CacheBlend 中的特殊掩码 · 矩形 Q/K 的右下角因果掩码（独立 SVG · [L206](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L206) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/cacheblend-causal-corner.svg) · 3 步 · 21.72 / 10.99 px）<br>
  现有 2×4 矩形示范可见边界，读者可能以为它也按稀疏位置还原掩码。在两行旁分别贴原下标 2、3 与 1、3 两组标签。后者圈出第一行额外可见的 K2，链接算法设计的反例。
- **图 07.08 · P1 重绘**　4.3 瓶颈分析（Mermaid · graph · [L230–236](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L230-L236) · 16 / 9.59 px）<br>
  以 1K、10K 直接判定瓶颈，没有批量、设备和推理阶段。换成同设备下两组长度的算量与读写量表，注明哪些是估算，把实际瓶颈留给测量。
- **图 07.09 · P2 重绘**　5.1 什么是注意力稀疏性？（Mermaid · graph · [L248–259](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/02-attention-mechanism.md#L248-L259) · 16 / 16 px · 深色节点需查对比度）<br>
  五个等宽节点只靠绿色强调 0.85，难比较其余质量。按原五个权重画等比例条，标出最大项和剩余 0.15，不直接视作 KV 偏差分数。

<a id="p08"></a>

### 08　LLM 推理流程

**修订稿**　[LLM 推理流程](../../content/cacheblend/00-prerequisites/03-llm-inference.md) · 1 张时序图、2 张状态图

原审查 P0 · 正文 · 理解注意力

**首个输出由哪一步产生，CacheBlend 在哪一步节省计算？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L6) 与 [L15–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L15-L41) 的首 token 边界不清。[L89–101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L89-L101) 给出的最终分词丢失重复的 low 和空格，不能复原输入。[L354–367](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L354-L367) 分配量正好等于需求，却标为严重浪费。
- **改法**　固定同一条短提示走分词、预填充、采样与下一步。将批处理、分页与 Roofline 分流到专章，保留原型介入点。
- **验收**　能从 token 还原原字符串，并指出只生成一个输出时为何无需把它再作为输入前向。　同读 vLLM · [LLM 生成过程](03-vllm.md#p13)

- **图 08.01 · P1 修改**　1.1 推理流程总览（Mermaid · sequenceDiagram · [L15–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L15-L41) · 12.17 / 5.53 px）<br>
  图把生成第一个 token 也留给了循环。在 prefill 末尾画首个采样值 6，循环从读取 6 开始，最后一条箭头标明这里按整段返回。
- **图 08.02 · P2 删除**　2.2 常见 Tokenization 方法（Mermaid · graph · [L76–85](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L76-L85) · 10.85 / 4.93 px）<br>
  分词方法的串联箭头容易被看成实际处理管线。保留一张对照表和 BPE 小例，强调同一手册分词边界是否一致。
- **图 08.03 · P0 修改**　2.3 BPE 算法示例（文本示意 · [L89–101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L89-L101)）<br>
  最终列表只有 low、er、est，拼接后与三词输入不同。分开写“合并词表”和“本句切分”，保留两处空格以及重复的 low，最后按顺序拼回原句。
- **图 08.04 · P1 修改**　3.1 什么是 Prefill？（Mermaid · graph · [L111–122](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L111-L122) · 5.75 / 2.62 px）<br>
  只有最后一层连到 KV，容易误读为全模型只有一份。每层向旁边写本层 K、V，最后一层另引末位置到 logits 和第一个采样结果。
- **图 08.05 · P1 重绘**　3.4 CacheBlend 对 Prefill 的优化（Mermaid · graph · [L157–170](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L157-L170) · 16 / 15 px）<br>
  100% 计算量对比 15% token 混合了两种单位。分列文档数、筛选位置数、必算后缀和读回字节，耗时独立记录，声明比率仅为例子。
- **图 08.06 · P2 保留**　4.1 什么是 Decode？ · 一轮 decode 读取什么、留下什么（时序 SVG · [L180–200](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L180-L200) · 4 步 · 17.92 / 13.88 px）<br>
  t3 产生 KV、t4 成为下步输入的界线清楚。将总览最后输出也命名为 t3，沿用此图四步，在末尾注明 t4 的 KV 仍未写入。
- **图 08.07 · P1 修改**　4.4 Decode 的瓶颈（Mermaid · graph · [L237–246](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L237-L246) · 14.2 / 6.46 px）<br>
  读权重和读 KV 汇入固定的 10–30% 利用率，没有测试条件。选短、长历史两行，列每步读权重与 KV 的估算字节，删去未经测量的利用率。
- **图 08.08 · P2 合并**　5.1 两种瓶颈（Mermaid · graph · [L254–267](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L254-L267) · 16 / 7.81 px）<br>
  阶段名直接等同两种受限状态，遗漏批量对计算强度的影响。并入 Roofline，给各阶段标示例点并注明输入长度和并发，允许同阶段落在不同侧。
- **图 08.09 · P1 重绘**　5.2 Roofline 模型（文本示意 · [L271–285](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L271-L285)）<br>
  字符坐标没有刻度与拐点，无法从算量读出上界。横轴用 FLOP/B，纵轴用 FLOP/s，带宽斜线与计算平台相交，标一个向右移动的示意点和条件。
- **图 08.10 · P1 合并**　6.1 传统 Batching 的问题（Mermaid · graph · [L301–309](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L301-L309) · 13.15 / 5.98 px）<br>
  槽位不能补入和响应必须等齐被写成同一件事。与下图用同一组 A、B、C 画上下两行，分开标 B 可返回、槽位可被 C 占用的时刻。
- **图 08.11 · P2 保留**　6.2 Continuous Batching · 每一步结束后，空槽可以接新请求（状态 SVG · [L315–337](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L315-L337) · 3 步 · 17.91 / 15.11 px）<br>
  两槽示例能看出换人，等待中的 C 在首帧缺少独立位置。增加排队行，首帧列 C，第二帧从队列到 B 的旧槽，注明假设预算足够。
- **图 08.12 · P0 重绘**　7.2 传统 KV Cache 的问题（Mermaid · graph · [L354–367](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L354-L367) · 13.22 / 6.01 px）<br>
  1000、500、800 个需求与申请完全相同，无法推出图中的浪费。给各请求同一上限 1024，按实际长度画实色和预留条，数出 772 个未用位置，区分外部空洞。
- **图 08.13 · P2 修改**　7.3 PagedAttention 解决方案（Mermaid · graph · [L376–393](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L376-L393) · 16 / 8.44 px）<br>
  请求与物理块相连但没有表示逻辑顺序。在 R1 旁加页表 1、3，R2 加 2、4，用块长 4 标出 R1 位置 4 落到物理块 3 首格。
- **图 08.14 · P2 合并**　7.4 CacheBlend 在 vLLM 中的实现（Mermaid · graph · [L404–423](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/03-llm-inference.md#L404-L423) · 7.01 / 3.19 px）<br>
  “修改”连向字段和动作混用了两类关系。将旧版 vLLM 原型标在标题，保留模型到后端的调用，字段改成随调用传入的标签，展开留到实现章。

<a id="p09"></a>

### 09　KV Cache 基础原理

**修订稿**　[KV Cache 基础原理](../../content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md) · 3 张状态图

原审查 P1 · 正文 · 理解注意力

**相同文档在新提示里能命中多少？**

- **现状**　[L254–304](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L254-L304) 没先给缓存内的旧提示就比较 A、B 的可用性。[L457–470](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L457-L470) 的 15% 与大于 95% 又缺模型、任务和指标定义。
- **改法**　先用固定旧请求分开普通连续命中与文档候选，再接选择性更新的误差来源。容量计算保留为旁例，性能转实验篇。
- **验收**　能给出普通前缀的第一个失配块，解释文档候选为何仍需检查。　同读 UCM · [KV Cache 核心概念](07-ucm.md#p09)

- **图 09.01 · P2 合并**　1.1 自回归生成的重复计算问题（Mermaid · graph · [L17–29](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L17-L29) · 7.87 / 3.58 px）<br>
  四步无缓存与下图三步有缓存无法直接比。统一到 A、B、C 三次输入，左右数重复投影总数 6 和 3，读历史的动作另标。
- **图 09.02 · P1 修改**　1.2 KV Cache 的解决方案 · 生成第三个词时复用前两个位置（状态 SVG · [L35–60](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L35-L60) · 3 步 · 17.91 / 15.11 px）<br>
  图题说生成第三个词，最后一帧已把 C 当输入并存入第三格。改题为“处理第三个位置”，单列预测输出与已缓存位置，避免状态相差一步。
- **图 09.03 · P2 修改**　2.1 每层的 KV Cache（Mermaid · graph · [L81–99](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L81-L99) · 14.15 / 6.43 px）<br>
  各层结构没有指向后文容量公式中的每个因子。放大一层的一组 K 与 V，按位置、KV 头、维度标三个轴，最后乘层数与元素字节。
- **图 09.04 · P2 保留**　3.3 KV Cache 内存占用趋势 · 每个输入位置占 128 KiB 时（状态 SVG · [L207–229](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L207-L229) · 3 步 · 17.91 / 15.11 px）<br>
  128 KiB 每位置与各长度结果可以核算，图中逐帧显示不易比较。三个长度并列在同一容量轴，分别标 128 MiB、512 MiB、2 GiB，注明不计块对齐。
- **图 09.05 · P2 修改**　4.1 复用的动机（Mermaid · graph · [L241–250](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L241-L250) · 16 / 7.94 px）<br>
  共用系统提示无法说明后续文档是否也可共用。以系统、手册、问题三段固定顺序，第二条请求只改问题，给两条相同前缀画一条括线。
- **图 09.06 · P2 保留**　4.2 Prefix Caching · 相同前缀在哪一块结束（状态 SVG · [L256–281](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L256-L281) · 3 步 · 17.91 / 15.11 px）<br>
  两完整块共用的正例很清楚，未展示中间失配。沿用前三帧，再加一行在手册前插 R，标从该处停止连续命中。
- **图 09.07 · P1 重绘**　4.3 CacheBlend 的创新（Mermaid · graph · [L289–304](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L289-L304) · 16 / 8.82 px）<br>
  左右都是 A 接 B 再接问题，却分别写只能复用 A 和能用 A、B。先列旧缓存包含 A 与单独 B，再画新输入 A+B。明确 B 仅是候选，若旧输入已为 A+B，普通前缀也可覆盖两块。
- **图 09.08 · P2 修改**　5.1 优化方法总览（Mermaid · graph · [L312–320](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L312-L320) · 16 / 9.49 px）<br>
  将头数与精度压缩写成固定倍数，看不出基准。改成对照表，32 到 8 个 KV 头、每元素 2 到 1 字节分别计算，分页另列为分配策略。
- **图 09.09 · P2 合并**　6.1 RAG 场景描述（Mermaid · graph · [L396–412](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L396-L412) · 8.57 / 3.9 px）<br>
  三份检索结果汇入同一框，丢掉了本节最重要的排列顺序。沿下一图的 M 和 R 画两次检索排名，箭头落在具体拼接位置，末尾标不同问题。
- **图 09.10 · P2 保留**　6.3 Cross-Attention 的问题 · M 的位置和上文同时改变（状态 SVG · [L426–451](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L426-L451) · 3 步 · 17.91 / 15.11 px）<br>
  位置和上文同时改变的对照成立，可以再隔离两个因素。给 M 加原、新起点及新读到的 R 标记，链接无位置编码也发生偏差的标量实验。
- **图 09.11 · P1 修改**　6.4 CacheBlend 的解决方案（Mermaid · graph · [L457–470](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/00-prerequisites/04-kv-cache-fundamentals.md#L457-L470) · 6.47 / 2.94 px）<br>
  “仅重算 HKVD”漏了新后缀，且图内给无条件质量承诺。将选中文档位置与后缀两路合并再写回，末端改为按同一任务与全算结果对照。

<a id="p10"></a>

## 10　检索文档为什么难以复用

**修订稿**　[检索文档为什么难以复用](../../content/cacheblend/01-introduction/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**为什么换一次文档排名就要重算？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/01-introduction/_index.md#L8) 把排名和换序连在一起，只链第二篇，第一次阅读者可能跳过检索增强的背景。
- **改法**　补一行“问题决定检索结果，排名决定拼接次序”，链接背景与实验，文字足够。
- **验收**　能从排名改变推到共同前缀改变。　同读 [检索增强问答中的重复计算](#p11)

<a id="p11"></a>

### 11　检索增强问答中的重复计算

**修订稿**　[检索增强问答中的重复计算](../../content/cacheblend/01-introduction/01-background.md) · 正文与表格

原审查 P2 · 正文 · 理解问题

**怎么排除只是问题变长造成的延迟变化？**

- **现状**　[L6–10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/01-introduction/01-background.md#L6-L10) 已提出三个基准，但两个问题和材料顺序同时改动会混入长度影响。
- **改法**　用表固定同一问句和材料集合，只交换 R、M，再单列换问题的普通前缀场景，复用下篇图。
- **验收**　能给出两条等长对照输入及各自能验证的现象。　同读 [同一份手册换了位置，KV 还能用吗？](#p12)

<a id="p12"></a>

### 12　同一份手册换了位置，KV 还能用吗？

**修订稿**　[同一份手册换了位置，KV 还能用吗？](../../content/cacheblend/01-introduction/02-problem-definition.md) · 1 张独立 SVG

原审查 P1 · 正文 · 理解问题

**即便不使用位置编码，上文改变也会影响 M 吗？**

- **现状**　[L20–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/01-introduction/02-problem-definition.md#L20-L39) 的 CPU 反例有可核对数值，但从输入到第二层的变化只给代码结果，第一步矩阵运算门槛高。
- **改法**　把术语说明移到图前，手算 M 第一个位置原值 1、加入 3 后的加权值约 2.7616，保留代码作复核。
- **验收**　能指出第一层输出何时分歧、为什么第二层不能无条件复用。　同读 [高偏差 token 与选择性重计算](#p14)

- **图 12.01 · P1 修改**　开篇 · 同一份手册换了位置，KV 还能用吗？ · 文档的位置改变以后（独立 SVG · [L10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/01-introduction/02-problem-definition.md#L10) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/cacheblend-reorder.svg) · 3 步 · 23.79 / 12.04 px）<br>
  图解释 M 被后移，缺少和下面标量算例的对应。将 M 分成 1、2 两格，前插 R 为 3，新增从 M 首位指向 R 的可见线，末帧并排旧 1 与新 2.7616。

<a id="p13"></a>

## 13　偏差与选择性重计算

**修订稿**　[偏差与选择性重计算](../../content/cacheblend/02-theory/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**为什么不直接在每一层找偏差最大的位置？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/_index.md#L8) 说明获取真值昂贵，但没有把三个子页的职责拆开。
- **改法**　用文字按“离线偏差、在线代理、更新哪些行”组织三条入口。
- **验收**　能找到理论指标与原型决策的不同计算位置。　同读 [高偏差 token 与选择性重计算](#p14)

<a id="p14"></a>

### 14　高偏差 token 与选择性重计算

**修订稿**　[高偏差 token 与选择性重计算](../../content/cacheblend/02-theory/01-core-concepts.md) · 正文与表格

原审查 P2 · 正文 · 理解筛选原理

**预算限制的是文档位置数，还是所有计算位置数？**

- **现状**　[L8–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/01-core-concepts.md#L8-L14) 写了后缀也参与，表中没有展示它如何改变工作集规模。
- **改法**　补算例表，四个候选中留一个，另加一个必算问题，复用选择篇柱图，避免重复绘图。
- **验收**　能说明 25% 的文档预算仍会留下两行查询。　同读 [HKVD 选择算法](#p31)

<a id="p15"></a>

### 15　数学基础

**修订稿**　[数学基础](../../content/cacheblend/02-theory/02-mathematical-foundations.md) · 正文与表格

原审查 P1 · 正文 · 理解筛选原理

**为什么不能把注意力权重直接当成缓存偏差？**

- **现状**　[L31–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/02-mathematical-foundations.md#L31-L47) 的逐元素差值和注意力矩阵范数不同，[L107–116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/02-mathematical-foundations.md#L107-L116) 却把高权重直接连到高偏差。
- **改法**　先分开原始差向量、原型对 V 的平方和、离线注意力差。补同一位置权重高但 V 未变的例子，RoPE 证明移至附录。
- **验收**　能用差向量 1、2 算出选择分 5，并说明不能由该分推出任务正确率。　同读 [数学推导](#p43)

- **图 15.01 · P1 重绘**　2.3.3 注意力稀疏性的理论基础（Mermaid · graph · [L107–116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/02-mathematical-foundations.md#L107-L116) · 13.05 / 5.93 px）<br>
  用单向边把注意力稀疏和 HKVD 画成必然因果。上排画同一查询的权重，下排画新旧 V 差，给最高权重处零差值作反例。另注论文图 7 的样本范围。

<a id="p16"></a>

### 16　算法设计

**修订稿**　[算法设计](../../content/cacheblend/02-theory/03-algorithm-design.md) · 1 张状态图

原审查 P1 · 正文 · 理解筛选原理

**如何从一整段输入缩到少数行查询？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/03-algorithm-design.md#L6) 问四分之一预算，[L34–56](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/03-algorithm-design.md#L34-L56) 最后从四个保留两个，[L76–103](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/03-algorithm-design.md#L76-L103) 又由 1、3 换成 2、3。三组例子的目的没有先分开。
- **改法**　用四个文档位置和一个后缀跑完单检查层，再将渐进筛选和矩形掩码作为独立变体，说明[原型默认检查层](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L300-L310)。
- **验收**　能区分候选、压紧后的行号和原始位置，还能说明每层可访问的 KV 长度。　同读 [注意力机制深度解析](#p07)

- **图 16.01 · P1 修改**　2.4.3 Gradual Filtering（渐进过滤）方案 · 渐进筛选怎样缩小候选集（状态 SVG · [L34–56](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/03-algorithm-design.md#L34-L56) · 3 步 · 17.91 / 15.11 px）<br>
  候选从 4 变 3 再变 2，未展示哪个分数导致剔除。若沿用四分之一预算，末轮只留一位。各轮列偏差与名额，明确这是渐进策略示意，后缀始终另列。
- **图 16.02 · P1 修改**　2.4.4 选择性重计算的工作流程 · 稀疏 Q 与完整 KV 的位置关系（状态 SVG · [L76–101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/02-theory/03-algorithm-design.md#L76-L101) · 3 步 · 17.91 / 15.11 px）<br>
  后两帧格子相同，最终可见范围只能读图注。末帧展开两行四列矩阵，标出连续 2、3 和不连续 1、3 两例在 K2 列的差异。

<a id="p17"></a>

## 17　论文的缓存与加载设计

**修订稿**　[论文的缓存与加载设计](../../content/cacheblend/03-system-design/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**哪些组件是论文的设计，哪些能在示例脚本里找到？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/_index.md#L8) 列论文的三个角色，下一章直接换为 Python 文件名。
- **改法**　用三行职责表给出论文角色、可找到的原型行为和未覆盖能力，避免另起组件图。
- **验收**　不会把论文控制器当作必须导入的同名类。　同读 [整体架构](#p18)

<a id="p18"></a>

### 18　整体架构

**修订稿**　[整体架构](../../content/cacheblend/03-system-design/01-architecture.md) · 1 张 Mermaid、2 张时序图

原审查 P1 · 正文 · 理解论文设计

**谁查旧文档，谁决定更新的位置？**

- **现状**　[L12–76](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/01-architecture.md#L12-L76) 从论文组件转到旧 vLLM 字段，未解释两层抽象如何对应，三千行的估计也没有版本基准。
- **改法**　先以 R 未命中、M 命中走通一次请求，再给原型内实际调用与状态的对照，删除不影响理解的代码规模数字。
- **验收**　能沿一份 M 的缓存追到执行注意力的位置，并指出未命中的 R 由谁计算。　同读 [项目结构](#p23)

- **图 18.01 · P1 重绘**　3.1.1 CacheBlend 系统组件（Mermaid · graph · [L14–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/01-architecture.md#L14-L41) · 6.31 / 2.87 px · 深色节点需查对比度）<br>
  存储既是一个节点又是一个容器，控制器、Fusor、Store 的连线未标载荷。只保留三个职责区，设备作为 Store 内可选介质，虚线查键与安排读取，实线搬 M 的逐层 KV。
- **图 18.02 · P1 重绘**　3.1.2 与 vLLM 的集成（Mermaid · graph · [L47–76](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/01-architecture.md#L47-L76) · 7.22 / 3.28 px）<br>
  LlamaAttention 与后端形成独立小链，LlamaModel 到它的调用缺失。沿模型、解码层、注意力、后端连成主线，将 old_kvs 和状态写在交接箭头旁，标注研究原型。
- **图 18.03 · P2 修改**　3.1.3 数据流与控制流 · 检索到的两份文档如何进入模型（时序 SVG · [L80–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/01-architecture.md#L80-L100) · 4 步 · 17.92 / 13.88 px）<br>
  只说命中与未命中两类，读者不知道 M、R 分别走哪条路。固定文档顺序 R、M，标 R 计算、M 读回，汇入同一层时标明两段拼接顺序。

<a id="p19"></a>

### 19　Loading Controller

**修订稿**　[Loading Controller](../../content/cacheblend/03-system-design/02-loading-controller.md) · 1 张 Mermaid

原审查 P0 · 正文 · 理解论文设计

**时间刚好相等能保证答案质量吗？**

- **现状**　[L27–28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/02-loading-controller.md#L27-L28) 还要求与质量下限取较大值，[L30–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/02-loading-controller.md#L30-L42) 的图相等就采用该比例，省掉了下限约束。
- **改法**　先按每层同一单位给定全算 20 ms、加载 2 ms 的假设，再单独引入经验证的质量下限。把硬件结果留作对照。
- **验收**　在平衡点 10%、质量下限 15% 的例子里选 15%，不能由速度单独推断质量。　同读 [Pipeline 优化](#p21)

- **图 19.01 · P0 重绘**　3.2.2 重计算比例估算（Mermaid · graph · [L30–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/02-loading-controller.md#L30-L42) · 16 / 9.3 px）<br>
  调整比例的循环结束直接指向达到质量阈值，漏了正文的第二步。画时间平衡与质量实验两路，输入 10% 和 15%，汇合处取较大值，再回测端到端质量与延迟。
- **图 19.02 · P2 修改**　3.2.3 存储设备选择（Mermaid · graph · [L55–65](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/02-loading-controller.md#L55-L65) · 13.09 / 5.95 px）<br>
  四个介质标签只有快慢和贵贱，看不到哪个候选被排除。用候选表列费用和读一层时间，给 7 ms 计算预算，筛掉 16 ms，再在合格行中选最低成本。

<a id="p20"></a>

### 20　KV Cache Store

**修订稿**　[KV Cache Store](../../content/cacheblend/03-system-design/03-kv-cache-store.md) · 1 张时序图、1 张状态图

原审查 P1 · 正文 · 理解论文设计

**文本块查到以后能否原样送入注意力？**

- **现状**　[L21–24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/03-kv-cache-store.md#L21-L24) 把文档哈希称作与 vLLM 相同，未区分按文档找候选与按连续前缀判定可直接复用。[L51–52](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/03-kv-cache-store.md#L51-L52) 还把最近使用和使用频率放在一起。
- **改法**　对比 M 与 R+M 的两个键范围，将可取回与可直接用分开。用最近访问顺序解释 LRU，删掉频次保证。
- **验收**　能解释 M 可以被找到却仍需重算一部分，以及较常用的块为什么也可能最久未访问。　同读 [KV 融合算法](#p32)

- **图 20.01 · P1 修改**　3.3.2 Hash 映射机制 · 文档第一次出现与第二次出现（时序 SVG · [L26–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/03-kv-cache-store.md#L26-L46) · 4 步 · 17.92 / 13.88 px）<br>
  先存再取只有一个 M 名字，看不出匹配发生在什么上下文。让两次查找分别标 M 和 R+M，写回候选 M 后附原起点和新起点，下一跳明确交给融合器。
- **图 20.02 · P2 保留**　3.4.1 核心功能 · Fusor 怎样处理一层中的三段输入（状态 SVG · [L70–95](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/03-kv-cache-store.md#L70-L95) · 3 步 · 17.91 / 15.11 px）<br>
  B 与 Q 都参与计算是关键，B 和 Q 入选的原因不同。把 A、B 换成同一手册的两个位置，分别注旧值、筛选重算、必算后缀三种来源。

<a id="p21"></a>

### 21　Pipeline 优化

**修订稿**　[Pipeline 优化](../../content/cacheblend/03-system-design/04-pipeline-optimization.md) · 1 张时序图、1 张时间轴

原审查 P0 · 正文 · 理解论文设计

**两层的读和算重叠后，总耗时还剩多少？**

- **现状**　[L49–55](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/04-pipeline-optimization.md#L49-L55) 称 TTFT 不增加额外延迟，随后又说明排空仍计时。以纯加载为基准，最后一层计算并未消失。
- **改法**　先定义计时起止与基准，再用加载 4 ms、计算 3 ms 的理想两层例子推导总时长。将首尾开销和稳态分别呈现。
- **验收**　能算出串行 14 ms、重叠 11 ms，说明最后 3 ms 在哪里。　同读 [Loading Controller](#p19)

- **图 21.01 · P1 重绘**　3.5.1 流水线并行策略 · 第二层的加载覆盖了多少重算（状态 SVG · [L14–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/04-pipeline-optimization.md#L14-L39) · 3 步 · 17.91 / 15.11 px）<br>
  标题问覆盖多少，三个等宽时段却只表达次序。两行共用毫秒轴，读 L0 为 0–4、读 L1 为 4–8，计算分别为 4–7、8–11，圈出 7–8 的空档。
- **图 21.02 · P2 修改**　3.5.4 系统完整流程 · 一条融合请求怎样进入逐层流水线（时序 SVG · [L61–81](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/03-system-design/04-pipeline-optimization.md#L61-L81) · 4 步 · 17.92 / 13.88 px）<br>
  整条请求的顺序没有指明同步点是否每层重复。在取缓存与更新之间圈出逐层循环，放入下一层预取分支，最后才连到首次采样。

<a id="p22"></a>

## 22　论文原型的源码实现

**修订稿**　[论文原型的源码实现](../../content/cacheblend/04-implementation/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**如何从同一轮融合查到三个文件？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/_index.md#L8) 只给进入顺序，未说明执行时要看什么值。
- **改法**　用文字列 collect、状态、imp_indices 三个断点与对应章节，入口注明作者原型版本。
- **验收**　按一次选择的索引可反查模型层和后端。　同读 [项目结构](#p23)

<a id="p23"></a>

### 23　项目结构

**修订稿**　[项目结构](../../content/cacheblend/04-implementation/01-project-structure.md) · 1 张时序图

原审查 P1 · 正文 · 追踪原型源码

**脚本到底会调用多少次生成？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/01-project-structure.md#L6) 简称两次前向，[原型脚本](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/example/blend.py#L45-L106) 先循环收集各片段，后面才有两次整段对照。
- **改法**　先列每片段一次收集、一次融合、一次完整对照，再以各阶段连接三个源码入口。
- **验收**　给出 N 个待收集片段，可数出该段代码 N+2 次 generate 调用，不等同于模型前向次数。　同读 [原型和 LMCache 的源码入口](#p41)

- **图 23.01 · P3 修改**　目录结构概览（文本示意 · [L10–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/01-project-structure.md#L10-L39)）<br>
  目录树同时展开数据文件和框架目录，第一次看难找修改点。正文只留脚本、llama、xformers 三条相对路径和职责，完整树移至源码索引。
- **图 23.02 · P2 修改**　依赖关系图（Mermaid · graph · [L52–69](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/01-project-structure.md#L52-L69) · 4.36 / 1.98 px · 深色节点需查对比度）<br>
  红色只标修改模块，没有呈现两次模式切换。沿示例到后端保留实线调用，在模型和注意力间写 collect 与 check 下传的字段，避免仅靠颜色辨认。

<a id="p24"></a>

### 24　数据结构

**修订稿**　[数据结构](../../content/cacheblend/04-implementation/02-data-structures.md) · 1 张状态图

原审查 P1 · 正文 · 追踪原型源码

**哪一份数据由谁写，下次在何时读？**

- **现状**　[L22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/02-data-structures.md#L22) 的 [1] 注释“第 1 层”未区分索引和序数，[L40–79](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/02-data-structures.md#L40-L79) 的字段分组没有给值何时改变。
- **改法**　按收集、拼接、融合三个时点给旧 KV 与元数据填一行实例。说明零起点层索引，并区分 16% 默认值和教学预算。
- **验收**　能指出索引 1 对应第二个解码块，并说出哪个对象把数据从收集带到融合。　同读 [状态机](#p25)

- **图 24.01 · P2 重绘**　cache_fuse_metadata 详解（Mermaid · graph · [L40–64](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/02-data-structures.md#L40-L64) · 13.37 / 6.08 px）<br>
  分组清单和字段表重复，没画出 imp_indices 或 fake_q 的使用者。把字段作为行、阶段作为列，明确新建、写入、读取和清空，保留原表用于类型查询。

<a id="p25"></a>

### 25　状态机

**修订稿**　[状态机](../../content/cacheblend/04-implementation/03-state-machine.md) · 1 张状态图

原审查 P0 · 正文 · 追踪原型源码

**普通解码的 −1 是否表示不再计算当前词？**

- **现状**　[L14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/03-state-machine.md#L14) 写“仅使用缓存”，与基础篇处理 t3 时仍产生新 KV 的例子相冲突。状态 2 也漏掉了受保护后缀。
- **改法**　先区分普通解码和融合预填充，再按层索引展开 0、1、2。补上常规前向仍计算当前位置的说明。
- **验收**　能说出 −1 与 2 的输入来源，并指出普通完整预填充可一直为 0。　同读 [LLaMA 模型实现](#p26)

- **图 25.01 · P2 修改**　temp_status 状态定义 · 一次融合前向的层状态（状态 SVG · [L19–44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/03-state-machine.md#L19-L44) · 3 步 · 17.91 / 15.11 px）<br>
  三帧适合展示融合路径，但没有平行显示普通前向。保留三列，另列完整预填充 0、0、0 和普通解码 −1。用行数标清 Q 何时缩短。

<a id="p26"></a>

### 26　LLaMA 模型实现

**修订稿**　[LLaMA 模型实现](../../content/cacheblend/04-implementation/04-llama-model.md) · 1 张状态图

原审查 P1 · 正文 · 追踪原型源码

**层循环里究竟谁裁剪了残差？**

- **现状**　[L40–116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/04-llama-model.md#L40-L116) 只显式筛选 positions，图题却同时说三组张量缩短，缺少跨函数的一跳。
- **改法**　把[解码层残差筛选](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/model_executor/models/llama.py#L248-L267)与模型循环并读，按 1、4 两行走完，初始化样板折叠。
- **验收**　能在进入下一层前核对隐藏状态、残差、位置的行数和原下标。　同读 [KV 融合算法](#p32)

- **图 26.01 · P1 重绘**　层间数据传递图 · 检查层之后三组张量一起缩短（时序 SVG · [L120–140](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/04-llama-model.md#L120-L140) · 4 步 · 17.92 / 13.88 px）<br>
  位置索引被画成发送消息的主体，三组数组并未出现。改用五列格子，三行分别标后端输出、解码层残差和模型 positions，共用索引 1、4，旧 KV 保持五列。

<a id="p27"></a>

### 27　LLaMA Attention 实现

**修订稿**　[LLaMA Attention 实现](../../content/cacheblend/04-implementation/05-llama-attention.md) · 1 张时序图

原审查 P1 · 正文 · 追踪原型源码

**收集时存下的 K 是否已经旋转？**

- **现状**　[L85–99](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/05-llama-attention.md#L85-L99) 的 org_pos 注释写原始位置，读者可能理解成文档单独编码时的旧位置。
- **改法**　明确它来自组合输入未筛选前的位置数组，和当前压紧的 positions 并排。先读一次收集，再读融合，链接 RoPE 篇。
- **验收**　能在两次调用中分别圈出克隆、旧 K 旋转、新 Q/K 旋转的时点。　同读 [旧 K 在新位置怎样应用 RoPE](#p30)

- **图 27.01 · P2 修改**　RoPE 位置编码处理流程 · 一次 collect 前向保存了哪份 K（时序 SVG · [L116–136](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/05-llama-attention.md#L116-L136) · 4 步 · 17.92 / 13.88 px）<br>
  末步直接从正常前向过渡到后续融合，缺少两次调用的间隔。分为 collect 与 check 两栏，中间用一份克隆 K/V 跨栏，只给 K 标新位置旋转，V 原样传递。

<a id="p28"></a>

### 28　xFormers 后端

**修订稿**　[xFormers 后端](../../content/cacheblend/04-implementation/06-xformers-backend.md) · 2 张时序图

原审查 P0 · 正文 · 追踪原型源码

**作者演示脚本实际保护了几个后缀位置？**

- **现状**　[L328](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/06-xformers-backend.md#L328) 的 `len([q_ids + s_end])` 取外层单元素列表长度，恒为 1，[L395](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/06-xformers-backend.md#L395)、446 却将它解释成整个后缀。该写法来自[固定脚本](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/example/blend.py#L45-L52)。
- **改法**　保留原样摘录并标明实效，另给预期语义的例子，在最终分词序列中核对边界。将完整脚本和配置移到复现页，后端只讲选择与写回。
- **验收**　以两项 query、四项结束标记验证拼接长度 6、脚本赋值 1，分别列出进入后缀保护的下标。　同读 [HKVD 选择算法](#p31)

- **图 28.01 · P1 修改**　完整执行流程图 · 一次检查与后续一层各改哪份数据（时序 SVG · [L243–263](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/06-xformers-backend.md#L243-L263) · 4 步 · 17.92 / 13.88 px）<br>
  从筛选直接跳到整理输入，检查层和后续层的写回差异不够清楚。分两层显示压短 Q 与完整 KV，状态 1 只圈查询，状态 2 再把新值连回原位置并注明后缀。
- **图 28.02 · P0 修改**　数据流详解 · 示例脚本如何复用一次收集结果（时序 SVG · [L418–438](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/04-implementation/06-xformers-backend.md#L418-L438) · 4 步 · 17.92 / 13.88 px）<br>
  最后两次调用被压成一步，图中也没有呈现实际传入的 suffix_len。标循环收集结束、拼接、check 打开与关闭三段，给融合调用标脚本值 1，另注预期后缀需按实际 token 核验。

<a id="p29"></a>

## 29　位置、偏差和融合

**修订稿**　[位置、偏差和融合](../../content/cacheblend/05-algorithms/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**旧 K、筛选分数和新 KV 是同一个值吗？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/_index.md#L8) 将三步挤在一句话中，读者很难提前知道每步的输出交给谁。
- **改法**　用三行表写“对齐后的 K、原始位置索引、写回后的 K/V”，共用下面三篇的五格例，无需新增图。
- **验收**　能指出做筛选比较的是 V，写回时更新 K 和 V。　同读 [HKVD 选择算法](#p31)

<a id="p30"></a>

### 30　旧 K 在新位置怎样应用 RoPE

**修订稿**　[旧 K 在新位置怎样应用 RoPE](../../content/cacheblend/05-algorithms/01-rope-recovery.md) · 1 张独立 SVG

原审查 P1 · 正文 · 手算与算法

**K 已经旋转和没有旋转时各该怎么处理？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/01-rope-recovery.md#L6) 取 32 个位置，[L12](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/01-rope-recovery.md#L12) 图只移两格，两者的旧位置又都是 0，无法体现误加一次旧角度。
- **改法**　统一主例为移动两格，再给旧位置 1 到新位置 3 的反例。把原型和其他实现用两行公式对照。
- **验收**　能指出原始 K 施加 3θ，已在位置 1 的 K 只再转 2θ。　同读 [LLaMA Attention 实现](#p27)

- **图 30.01 · P1 修改**　原型保存的是旋转前的 K · 手册右移两格，K 怎样旋转（独立 SVG · [L12](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/01-rope-recovery.md#L12) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/cacheblend-rope-angle.svg) · 3 步 · 23.17 / 11.72 px）<br>
  零起点时整角和增量相等，动画看不出两种缓存的区别。固定一对维度，用两种起始角画同一终点 3θ，虚线标误转到 4θ 的结果，注明无法修复内容偏差。

<a id="p31"></a>

### 31　HKVD 选择算法

**修订稿**　[HKVD 选择算法](../../content/cacheblend/05-algorithms/02-hkvd-selection.md) · 1 张独立 SVG

原审查 P0 · 正文 · 手算与算法

**四个文档位置只够重算一个，为什么会得到两行？**

- **现状**　[L48–58](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/02-hkvd-selection.md#L48-L58) 追加的是输入末尾的索引，[L84–94](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/02-hkvd-selection.md#L84-L94) 却称其为新生成的 token。[L79–80](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/02-hkvd-selection.md#L79-L80) 的相关性判断也没有实验出处。
- **改法**　先给 A、B、C、D、Q 和 25% 教学预算，B 胜出后加必算输入 Q。再读[选择代码](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L204-L221)，与脚本实际后缀值分开。
- **验收**　能从四个分数写出零起点索引 1、4，并说明 Q 没参加排序。　同读 [KV 融合算法](#p32)

- **图 31.01 · P2 保留**　5.2.3 算法详解 · 重算预算只够一个文档位置（独立 SVG · [L67](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/02-hkvd-selection.md#L67) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/cacheblend-hkvd-bars.svg) · 3 步 · 23.17 / 11.72 px）<br>
  柱高、分数和独立的后缀区有效解释 top-1，缺少可传给下一篇的数字索引。原柱不变，在 B 和 Q 下方标 1、4，末帧并排显示索引及两行查询，动作直接衔接融合。

<a id="p32"></a>

### 32　KV 融合算法

**修订稿**　[KV 融合算法](../../content/cacheblend/05-algorithms/03-kv-fusion.md) · 2 张状态图

原审查 P0 · 正文 · 手算与算法

**写回旧缓存时，只有高偏差文档位置会更新吗？**

- **现状**　[L23–29](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/03-kv-fusion.md#L23-L29) 的注释说只有 HKVD，上一页的 imp_indices 还含后缀。[原型赋值](https://github.com/YaoJiayi/CacheBlend/blob/55ad02675939f783a38d579393527d218a7fd581/vllm_blend/vllm/attention/backends/xformers.py#L240-L245)使用整个索引，[L68](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/03-kv-fusion.md#L68) 的 15% 也不能当作完整内存占用。
- **改法**　沿用四个文档位和问题 Q，按 1、4 写回，另列旧缓存与新增工作集大小。把隐藏行压缩和缓存覆盖画成两个相反方向。
- **验收**　能列出旧 A、新 B、旧 C、旧 D、新 Q，且下一层只有两行工作输入。　同读 [HKVD 选择算法](#p31)

- **图 32.01 · P0 重绘**　5.3.3 融合过程图示 · 位置 1 和 3 怎样写回旧缓存（状态 SVG · [L38–63](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/03-kv-fusion.md#L38-L63) · 3 步 · 17.91 / 15.11 px）<br>
  四格中的 1、3 都称作筛选位置，丢掉前图必留的 Q，KV 也仅以 K 示意。用五列、K/V 两行，在 B 和 Q 同时标记新值，用不同描边注明一项来自筛选、一项来自后缀。
- **图 32.02 · P1 修改**　5.4.3 层间数据一致性 · 用同一索引压缩位置、残差和隐藏状态（状态 SVG · [L104–129](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/05-algorithms/03-kv-fusion.md#L104-L129) · 3 步 · 17.91 / 15.11 px）<br>
  压紧后的行号仍指向前例 1、3，无法与选择篇对账。三行数据都使用 1、4，末帧显示紧凑行 0、1 上方的原位标签，完整缓存继续保留五列。

<a id="p33"></a>

## 33　实验条件与结果

**修订稿**　[实验条件与结果](../../content/cacheblend/06-experiments/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**几倍加速是相对哪个基准？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/06-experiments/_index.md#L8) 先讲完整重算，却只链接结果，图 14 还有前缀缓存基准。
- **改法**　加两行比较表，先链接实验设置，分别列同负载下的延迟与同 TTFT 下的吞吐，避免新图。
- **验收**　能按比较指标选择正确的分母。　同读 [实验设置](#p34)

<a id="p34"></a>

### 34　实验设置

**修订稿**　[实验设置](../../content/cacheblend/06-experiments/01-setup.md) · 正文与表格

原审查 P2 · 正文 · 解读实验

**哪些条件必须相同才能比较两个结果？**

- **现状**　[L12–23](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/06-experiments/01-setup.md#L12-L23) 的实验机总卡数和各模型用卡数分开，[L61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/06-experiments/01-setup.md#L61) 才区分质量样本与扩展吞吐负载。
- **改法**　开头拆成质量、吞吐两张实验条件表，设备列注明总数与实际使用数，直接引用结果页曲线，不补架构图。
- **验收**　能指出 Yi-34B 的量化和用卡数，解释为何问答样本数不等于吞吐请求数。　同读 [怎样读论文里的延迟和吞吐量](#p35)

<a id="p35"></a>

### 35　怎样读论文里的延迟和吞吐量

**修订稿**　[怎样读论文里的延迟和吞吐量](../../content/cacheblend/06-experiments/02-results.md) · 1 张独立 SVG

原审查 P1 · 正文 · 解读实验

**如何在同一首字延迟下比较吞吐量？**

- **现状**　[L6–10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/06-experiments/02-results.md#L6-L10) 已限定基线与峰值，但只有倍数，初学者不知道怎样在图 14 上取对应点。
- **改法**　补一幅按原论文可核对的数据曲线或标明假设的读图演示，固定 TTFT 画水平线，在吞吐横轴读交点。保留冷启动和预热条件。
- **验收**　能分别指出 5 倍与 3.3 倍的比较对象，且不会把它们解读为每次请求都变快。　同读 [怎样设计可重复的融合实验](#p45)

<a id="p36"></a>

## 36　部署与适用条件

**修订稿**　[部署与适用条件](../../content/cacheblend/07-advanced/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**是否值得安装一套融合服务？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/07-advanced/_index.md#L8) 直接给出服务版本，在判断文档复用率之前就要求选择环境。
- **改法**　先链接适用条件，再以文字分成读研究原型、部署服务两路。
- **验收**　只有固定系统前缀的读者能找到更简单的比较基线。　同读 [哪些请求能从文档复用中受益](#p38)

<a id="p37"></a>

### 37　相关工作

**修订稿**　[相关工作](../../content/cacheblend/07-advanced/01-related-work.md) · 正文与表格

原审查 P1 · 正文 · 评估与部署

**同样把 M 放在 R 后，各方案还要做哪些计算？**

- **现状**　[L12–17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/07-advanced/01-related-work.md#L12-L17) 用“高、低、快”定性排序，[L40–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/07-advanced/01-related-work.md#L40-L41) 未标任务和存储条件。
- **改法**　保留表格，替换为旧输入、新输入、可直接使用的部分、需校正或重算的部分和证据出处，未测的速度留空。
- **验收**　能根据旧 M 与新 R+M 推导普通前缀的限制，并指出融合的潜在额外代价。　同读 [检索增强问答中的重复计算](#p11)

<a id="p38"></a>

### 38　哪些请求能从文档复用中受益

**修订稿**　[哪些请求能从文档复用中受益](../../content/cacheblend/07-advanced/02-limitations.md) · 正文与表格

原审查 P2 · 正文 · 评估与部署

**文档重复多少次才值得预存？**

- **现状**　[L6–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/07-advanced/02-limitations.md#L6-L14) 列出成本来源，缺一次按请求摊销的演算。
- **改法**　用表列假设建缓存耗费 20 ms、每次净省 5 ms 的累计结果，加入耗时反而增加的情形，引到实验附录。
- **验收**　能算出四次复用刚好回本，第五次才有净收益。　同读 [怎样设计可重复的融合实验](#p45)

<a id="p39"></a>

### 39　部署 CacheBlend 或复现论文原型

**修订稿**　[部署 CacheBlend 或复现论文原型](../../content/cacheblend/07-advanced/03-deployment-guide.md) · 1 张时序图

原审查 P1 · 正文 · 评估与部署

**服务能查到缓存与引擎能完成融合之间还差什么？**

- **现状**　[L10–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/07-advanced/03-deployment-guide.md#L10-L36) 切换本地启动和集群接入，[L38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/07-advanced/03-deployment-guide.md#L38) 又换为原型，实际读取和重算在 [L53](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/07-advanced/03-deployment-guide.md#L53) 才解释。
- **改法**　将服务与原型分为两个独立入口，先补进程图，标插件、查找、登记、读取、位移与推理端重算。给同前缀和换序两次请求列成功信号，集群参数按固定版本待实测。
- **验收**　能从日志区分仅启动、区间命中、回填成功、实际重算四个阶段，并说出脚本计时起点。　同读 [把参数交给正确的组件](#p42)

<a id="p40"></a>

## 40　配置、源码与评测索引

**修订稿**　[配置、源码与评测索引](../../content/cacheblend/appendix/_index.md) · 文字导航

原审查 P3 · 章节入口 · 选读与导航

**从哪里追到一次异常匹配？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/_index.md#L8) 有四条查阅链接，数学、术语和 FAQ 只能再翻目录。
- **改法**　保留紧凑文字索引，按概念、实现、排障、实验分组，去掉和自动列表重复的标题。
- **验收**　读者可直接找到偏差公式或配置归属。　同读 [原型和 LMCache 的源码入口](#p41)

<a id="p41"></a>

### 41　原型和 LMCache 的源码入口

**修订稿**　[原型和 LMCache 的源码入口](../../content/cacheblend/appendix/A-code-index.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**要改查找条件还是后端选取逻辑，应看哪份实现？**

- **现状**　[L6–15](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/A-code-index.md#L6-L15) 链接精确到文件，却没标出应观察的输入输出。
- **改法**　保留表，追加函数与观测字段列，按脚本、模型、后端和独立服务分组，直接回链实现图。
- **验收**　能从 imp_indices 找回 xformers.py，从匹配区间跳到服务侧。　同读 [项目结构](#p23)

<a id="p42"></a>

### 42　把参数交给正确的组件

**修订稿**　[把参数交给正确的组件](../../content/cacheblend/appendix/B-config-reference.md) · 正文与表格

原审查 P1 · 附录 · 按需查阅

**一个配置项属于服务、插件还是原型脚本？**

- **现状**　[L7–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/B-config-reference.md#L7-L14) 并列命令参数与模型内部字段，suffix_len 的注释还缺脚本实值限制。
- **改法**　按进程和版本拆表，补设置入口与生效证据，后缀行链接后端篇的长度反例，保留为查表页。
- **验收**　能解释为什么向服务传原型字段无法复现同一选择策略。　同读 [xFormers 后端](#p28)

<a id="p43"></a>

### 43　数学推导

**修订稿**　[数学推导](../../content/cacheblend/appendix/C-math-derivations.md) · 正文与表格

原审查 P1 · 附录 · 按需查阅

**从偏差排序能推出最优重算集合吗？**

- **现状**　[L101–112](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/C-math-derivations.md#L101-L112) 断言 NP-hard 并将层间相关写成必然，未给证明。[L128–140](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/C-math-derivations.md#L128-L140) 列出精确分层稀疏度却无对应数据位置，结论待核实。
- **改法**　将旋转等式、启发式排序、实验观察分节。删去或补证复杂性与测量数字，给四取一的小表比较输出误差，不再重复位置图。
- **验收**　能区分可推导的等式、经验排序与依赖数据集的观测，说明阈值统计是否含因果遮蔽格。　同读 [数学基础](#p15)

<a id="p44"></a>

### 44　查找、读取和重算分别怎样排查

**修订稿**　[查找、读取和重算分别怎样排查](../../content/cacheblend/appendix/D-troubleshooting.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**有相同手册却无收益，应该先检查什么？**

- **现状**　[L8–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/D-troubleshooting.md#L8-L16) 三段分别讲匹配、插件和重算，缺从一个症状跳向证据的路径。
- **改法**　用排障表列零匹配、命中未搬运、已读回但答案偏移，对应 token 边界、插件记录和重算集合，复用部署篇进程图。
- **验收**　能对“有命中但没读回”选取传输证据，避免先调重算率。　同读 [部署 CacheBlend 或复现论文原型](#p39)

<a id="p45"></a>

### 45　怎样设计可重复的融合实验

**修订稿**　[怎样设计可重复的融合实验](../../content/cacheblend/appendix/E-benchmarks.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**怎样让自己的三组实验能被复核？**

- **现状**　[L6–17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/E-benchmarks.md#L6-L17) 说明该记录什么，尚缺每条记录对应哪次运行、是否冷启和起止点。
- **改法**　补一个示例数据行，列输入编号、方法、热度、计时起点、命中与重算数、质量和单位，沿用结果篇图。
- **验收**　能从同一输入的三个方法配对计算增益，并发现混入不同计时口径的记录。　同读 [怎样读论文里的延迟和吞吐量](#p35)

<a id="p46"></a>

### 46　术语表

**修订稿**　[术语表](../../content/cacheblend/appendix/F-glossary.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**这里的 Cross-Attention 和编码器、解码器之间的交叉注意力相同吗？**

- **现状**　[L15](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/F-glossary.md#L15) 只给跨块定义，[L19](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/F-glossary.md#L19)、50 两次解释 HKVD，缺与原型代理分数的区别。
- **改法**　沿用表，给术语加适用范围与首个算例链接，合并重复项，标出“跨文档的因果自注意力”语境。
- **验收**　能用 R 与 M 的依赖说明该词，并指出理论偏差与筛选分的差别。　同读 [注意力机制深度解析](#p07)

<a id="p47"></a>

### 47　CacheBlend 常见问题

**修订稿**　[CacheBlend 常见问题](../../content/cacheblend/appendix/G-faq.md) · 文字与示例

原审查 P2 · 附录 · 按需查阅

**看完短答案后怎样亲自验证？**

- **现状**　[L8–20](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/cacheblend/appendix/G-faq.md#L8-L20) 包括位置变化、命中诊断、比率选择与 V 分数，最后又换成三候选例。
- **改法**　把四问分别链接到 CPU 反例、部署检查、实验表和 B、Q 柱图，沿用四候选数值，保持 FAQ 为简短文字。
- **验收**　能根据最后一问继续算出受保护后缀与筛选位组成的完整索引。　同读 [查找、读取和重算分别怎样排查](#p44)
