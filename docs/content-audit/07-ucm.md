# UCM 文章与配图审查

[返回修订总览](README.md) · 修订 50 页，含原 P0 2 页 · 现有 4 张 Mermaid、39 张 SVG，共 156 个 SVG 步骤。

沿同一本手册追三件事。调度器认出多少连续前缀，谁给出目标地址，模型在何时能读。先用主机缓冲例子验证读回，再接真实模型。以 UCM v0.9.1 为准，普通前缀示例配 vLLM 0.30.0，增强功能按各自的支持表判断。

**初读顺序**　[从两次请求看 UCM 如何复用前缀](#p04) → [KV Cache 核心概念](#p09) → [从 vLLM 的一个调度步理解 UCM](#p10) → [POSIX 后端怎样定位并读写一个缓存块](#p15) → [用两次请求验证 vLLM 外部前缀缓存](#p06)

**深入阅读**　[vLLM V1 Connector 中一次命中的调用顺序](#p31) → [在 UCMConnector 中找到实际执行的路径](#p32) → [Host Cache 在读取和写回时的职责](#p16) → [一次设备与主机之间的 KV 复制](#p38) → [怎样从指标区分 HBM、UCM 和存储读取](#p39) → [沿着缓存读写路径定位问题](#p46)

**本栏目录**　[栏目入口](#p01) · [UCM 概述](#p03) · [前置知识](#p07) · [存储层](#p12) · [稀疏注意力与模型增强](#p20) · [vLLM 集成](#p30) · [传输、指标与日志](#p37) · [部署、测量与排障](#p42) · [设计决策](#p47)

**原 P0 对照**　[KV Cache 核心概念](#p09) · [GPU/CPU 内存层级与数据传输](#p11)

以下记录保留修订前的标题、问题与原图编号，供逐项核对。每页的“修订稿”链接打开当前正文，行号和图源回到审查时的提交。字号是旧图在桌面和手机正文栏的估算中位数，单位为 px。原图合并、改画或改成表格后不再沿用旧编号。参见[复核方法](README.md#checks)。

<a id="p01"></a>

## 01　UCM

**修订稿**　[UCM](../../content/ucm/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**第二次提问能少算哪段？**

- **现状**　[L8–10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/_index.md#L8-L10) 从复用手册很快跳到多引擎部署，新手容易把外部缓存与引擎本地命中混在一起。
- **改法**　保留两个问题，文字标明第一份 KV 曾在设备上、现由存储提供，再分流到前置知识和部署。
- **验收**　能说出改变问题与改变手册开头的不同后果。　同读 [从两次请求看 UCM 如何复用前缀](#p04)

<a id="p02"></a>

### 02　UCM 阅读指南

**修订稿**　[UCM 阅读指南](../../content/ucm/README.md) · 正文与表格

原审查 P2 · 导读 · 选读与导航

**应该先查运行环境还是先读缓存原理？**

- **现状**　[L5–12](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/README.md#L5-L12) 的表适合安装者，首次阅读者会先碰到 ABI 和芯片名。
- **改法**　表首加一行不依赖设备的手算路径，安装矩阵作为实操入口，避免重复栏目首页。
- **验收**　无 GPU 的读者也能找到块大小与命中计算的例子。　同读 [按推理引擎、设备和 Python ABI 部署](#p43)

<a id="p03"></a>

## 03　UCM 概述

**修订稿**　[UCM 概述](../../content/ucm/01-overview/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**如何证明第二次确实读回？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/_index.md#L9) 只链接开头与部署，略过中间追踪外部块的文章。
- **改法**　用三个带动词的链接串起“认出前缀、跟踪块、验证读取”，无需另图。
- **验收**　能从概述直达架构与验证两页。　同读 [从调度器跟踪一个外部缓存块](#p05)

<a id="p04"></a>

### 04　从两次请求看 UCM 如何复用前缀

**修订稿**　[从两次请求看 UCM 如何复用前缀](../../content/ucm/01-overview/01-introduction.md) · 1 张独立 SVG

原审查 P1 · 正文 · 第一次验证

**手册相同，为什么有时仍需重算一部分？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/01-introduction.md#L6) 直接假设两个完整块，边界 token 从何而来要到 [L12](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/01-introduction.md#L12) 才能猜测。
- **改法**　先画简化分词，手册 9 个位置、每块 4 个，余下 1 个连同新问题交给引擎。把“已释放设备缓存”的前提移到图前，衔接块管理。
- **验收**　能圈出前 8 个可复用位置，并预测改动位置 5 后只剩一个完整前缀块。　同读 [从 vLLM 的一个调度步理解 UCM](#p10)

- **图 04.01 · P1 修改**　开篇 · 从两次请求看 UCM 如何复用前缀 · 第二条请求从哪里拿到前缀 KV（独立 SVG · [L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/01-introduction.md#L8) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/ucm-refill.svg) · 4 步 · 23.79 / 12.04 px）<br>
  第三帧设备格已清空，最后一帧同时出现前缀和后缀，读者看不到分配及等待。沿用上下两层，增画 B 分配空槽、两个块就绪，再点亮余下 1 个位置和问题。用块号标明传输方向。

<a id="p05"></a>

### 05　从调度器跟踪一个外部缓存块

**修订稿**　[从调度器跟踪一个外部缓存块](../../content/ucm/01-overview/02-architecture-overview.md) · 1 张时序图

原审查 P1 · 正文 · 第一次验证

**调度器知道了命中，模型何时才能用？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/02-architecture-overview.md#L6) 写到等待，[L10–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/02-architecture-overview.md#L10-L14) 只有通往 POSIX 的单向箭头，[L24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/02-architecture-overview.md#L24) 又直接引入 MLA 与 rank。
- **改法**　先给一个块从查询到可读的全过程，再分 Host 命中与磁盘读取，共享布局例外移到补丁篇。
- **验收**　能在两条路径中分别指出数据提供方及模型的等待点。　同读 [vLLM V1 Connector 中一次命中的调用顺序](#p31)

- **图 05.01 · P1 重绘**　开篇 · 从调度器跟踪一个外部缓存块（Mermaid · flowchart · [L8–15](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/02-architecture-overview.md#L8-L15) · 7.71 / 3.51 px）<br>
  元数据与读请求由同一串无标签箭头表示，易误以为每次都访问文件。上排调度器传请求号与目标块，下排画 Host 直回和缺失后读文件两路，实线传 KV，虚线标就绪通知。

<a id="p06"></a>

### 06　用两次请求验证 vLLM 外部前缀缓存

**修订稿**　[用两次请求验证 vLLM 外部前缀缓存](../../content/ucm/01-overview/03-quick-start.md) · 1 张时序图

原审查 P1 · 正文 · 第一次验证

**第二次收到回答就证明磁盘读回了吗？**

- **现状**　[L38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/03-quick-start.md#L38) 要求等异步保存结束，[L44–51](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/03-quick-start.md#L44-L51) 连发两次只打印回答。[L54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/01-overview/03-quick-start.md#L54) 也未演示如何区分 Host 命中与 POSIX 读取。
- **改法**　把请求拆为两步，在中间展示同版完成日志或可读性查询。补一张请求、Host、文件时间轴与指标差分表，关联指标篇，未验证的命令标待实测。
- **验收**　读者能判断外部命中增加而文件读取无增量时，仍缺哪些磁盘证据。　同读 [怎样从指标区分 HBM、UCM 和存储读取](#p39)

<a id="p07"></a>

## 07　前置知识

**修订稿**　[前置知识](../../content/ucm/00-prerequisites/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**为什么要先认识块？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/_index.md#L9) 预设已经知道 prefill，且唯一跳转直达调度步。
- **改法**　按一次生成、KV 字节、分块、传输列出四个短问题，允许熟悉张量的读者直接跳到第三问。
- **验收**　能从前置页找到第一次计算 KV 的位置。　同读 [KV Cache 核心概念](#p09)

<a id="p08"></a>

### 08　Transformer 与注意力机制基础

**修订稿**　[Transformer 与注意力机制基础](../../content/ucm/00-prerequisites/01-transformer-attention.md) · 1 张 Mermaid、2 张状态图

原审查 P1 · 正文 · 理解基础原理

**生成下一个词时哪些量可以沿用？**

- **现状**　[L67–108](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L67-L108) 一次给出整段矩阵，[L118–120](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L118-L120) 的平方增长没说明是整段计算，易与单步读取混淆。
- **改法**　先走甲乙丙预测丁，再手算一个查询、回到全矩阵，区分预填充与携带历史的单步。将训练中的梯度讨论移到拓展。
- **验收**　能解释为什么采样到丁时已有三份 KV，处理丁后才有四份。　同读 vLLM · [注意力机制原理](03-vllm.md#p11)

- **图 08.01 · P2 合并**　1.1 序列建模的挑战（Mermaid · graph · [L23–37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L23-L37) · 12.67 / 5.76 px）<br>
  RNN 的串行链只显示前后顺序，未展示注意力怎样缩短信息路径。与下一图共用甲乙丙，分别描出丙经乙获取甲、丙直接读甲两条路线，注明只比较一层。
- **图 08.02 · P1 修改**　1.2 注意力的核心思想（Mermaid · graph · [L45–55](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L45-L55) · 9.59 / 4.36 px）<br>
  “匹配”没有算出权重，数据库比喻容易暗示只返回一个值。保留 Q、K、V 三列，给甲乙等分数和 V 为 2、6，画出各占一半，输出 4。
- **图 08.03 · P1 重绘**　2.2 计算步骤详解（Mermaid · flowchart · [L81–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L81-L100) · 16 / 7.84 px）<br>
  流程列出投影、缩放、归一化，读者无法判断每一步影响哪个位置。用三行打分矩阵，先遮上三角，再展开最后一行的分数、概率和加权值，标清历史 K、V 读取位置。
- **图 08.04 · P2 修改**　3.1 为什么需要多头（Mermaid · graph · [L128–155](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L128-L155) · 12.53 / 5.7 px）<br>
  平行分支没有交代拆分和拼接前后的维度守恒。固定模型维度 4、两个头各 2 维，末端横向拼回 4 维，标出每个头各自读取的 K 和 V。
- **图 08.05 · P2 修改**　4.1 解码器结构（Mermaid · graph · [L180–195](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L180-L195) · 5.58 / 2.54 px）<br>
  完整 Decoder 层占主要篇幅，缓存边界不突出。淡化残差与前馈，只在注意力旁画本层历史 K、V 的读入与追加，并注明下一层另有缓存。
- **图 08.06 · P2 修改**　4.2 因果掩码（Causal Mask）（文本示意 · [L198–207](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L198-L207)）<br>
  四行 0 和 1 的说明又出现负无穷，混淆可见标记与加性偏置。以第三行为例并列布尔值 1、1、1、0 与加性偏置 0、0、0、负无穷，标明在 softmax 前应用。
- **图 08.07 · P2 保留**　4.3 自回归生成过程 · 模型怎样逐个生成新词（状态 SVG · [L210–235](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L210-L235) · 3 步 · 17.91 / 15.11 px）<br>
  第二帧丁已生成但 KV 仍空，是区分采样与再次执行的好例子。保留三帧，在丁下固定标出“已输出、待计算”，把这一差异作为下一篇开场问题。
- **图 08.08 · P2 重绘**　5.1 观察到的稀疏模式（Mermaid · graph · [L243–256](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/01-transformer-attention.md#L243-L256) · 16 / 16 px）<br>
  局部、起始和语义三类节点只有类型名，无法比较选择范围。画同一行八个历史位置并排三次，分别圈末两格、首格和远处相关格，注明只是选择示意。

<a id="p09"></a>

### 09　KV Cache 核心概念

**修订稿**　[KV Cache 核心概念](../../content/ucm/00-prerequisites/02-kv-cache-fundamentals.md) · 3 张状态图

原审查 P0 · 正文 · 理解基础原理

**一份 KV 究竟占多少内存？**

- **现状**　[L115–128](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L115-L128) 用总注意力头数代入并混用 KB 与 KiB。即按末行所列参数，2×120×128×128×2 也只有 7,864,320 B，与 15.36 MB 不符。
- **改法**　先用状态图的两头小例推导每层字节，再按实际 KV 头数计算，分开张量有效量与分配容量。删去无依据的模型猜测，对照 Dynamo 的容量表。
- **验收**　能把 32 层、32 个 KV 头、维度 128、FP16 的单位置算成 512 KiB，2048 个位置为 1 GiB。　同读 NVIDIA Dynamo · [KV Cache 原理](05-dynamo.md#p30)

- **图 09.01 · P1 合并**　1.1 自回归生成的重复计算问题（Mermaid · sequenceDiagram · [L23–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L23-L40) · 16 / 14.21 px）<br>
  “生成 Token 1”与“计算 K1”同列，容易把生成结果当成本轮输入。与下一图对齐输入甲、乙、丙三步，逐行数无缓存重复投影次数 1、2、3。
- **图 09.02 · P1 重绘**　1.2 KV Cache 的解决方案（Mermaid · sequenceDiagram · [L44–61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L44-L61) · 16 / 10.2 px）<br>
  消息箭头看不出复用后的工作量与仍须读取的历史。左右并排无缓存和有缓存，后者每步仅一格新投影，旧格画读箭头。让读者数出 6 次和 3 次的区别。
- **图 09.03 · P2 修改**　2.1 张量形状（文本示意 · [L70–85](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L70-L85)）<br>
  固定宽框把维名排在一起，单层、批次与单个头的范围难分清。改成形状表，逐轴列单位和示例值，分别列一份 K 与一份 V，再引出两倍系数。
- **图 09.04 · P1 修改**　2.2 内存布局（Mermaid · graph · [L89–106](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L89-L106) · 14.45 / 6.57 px）<br>
  32 个头、32 层放在两组框里，层到模型的箭头不表示内存布局。以两层两头为例，按层分组、每头一行、时间向右，标注为逻辑布局，实际块表转调度篇。
- **图 09.05 · P2 保留**　3.3 线性增长的挑战 · 长度翻倍时，KV 占用如何变化（状态 SVG · [L132–157](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L132-L157) · 3 步 · 17.91 / 15.11 px）<br>
  64、128、256 B 的递增可复算，位置数仅在切换的图注中。保留两头四维，把 1、2、4 个位置作为列头并列显示，强调每位置 64 B 不变。
- **图 09.06 · P2 修改**　4.1 时间特性（Mermaid · graph · [L173–192](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L173-L192) · 7.02 / 3.19 px）<br>
  整段写和逐次追加被概括为阶段名，看不到读取量增长。把提示三格与新增两格排在同一横轴，逐步圈出读三写一、读四写一的范围。
- **图 09.07 · P2 合并**　4.2 空间特性（Mermaid · graph · [L196–210](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L196-L210) · 13.13 / 5.97 px）<br>
  全量读取与追加关系重复上一图，容易被误解成每步都要读外存。用上图的上下两行分别标设备读和设备写，另以虚线标外部缺失回填，限定全注意力场景。
- **图 09.08 · P3 删除**　5.1 问题汇总（Mermaid · mindmap · [L226–239](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L226-L239) · 14.88 / 6.76 px）<br>
  挑战思维导图重复相邻条目，并未展示它们随长度如何变化。改为长度从 1K 到 2K 时容量和单步历史读取的对照表，沿用已算单位置字节。
- **图 09.09 · P2 修改**　5.3 UCM 的核心思路（Mermaid · graph · [L253–270](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L253-L270) · 13.37 / 6.08 px）<br>
  一对一映射没有写明节省什么、付出什么。每行增列代价，多级存储对应搬运，前缀复用要求匹配，稀疏读取需验证质量。
- **图 09.10 · P2 修改**　6.1 前缀缓存（Prefix Caching）（文本示意 · [L276–284](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L276-L284)）<br>
  字符公共前缀不能直接给出能复用的块数。三行实际分词后才画共同边界，再按块长划整块与余数，不用汉字数代替 token 数。
- **图 09.11 · P1 修改**　6.2 多轮对话 · 第二轮对话可以接着哪部分算（状态 SVG · [L286–311](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L286-L311) · 3 步 · 17.91 / 15.11 px）<br>
  P1、A1 各占一格，最后的边界余量只写在说明里。把历史拆成 9 格，每 4 格画边界，前 8 格着色，末格与新问题同算，改模板时显示首处分叉。
- **图 09.12 · P2 修改**　6.3 RAG 检索增强（文本示意 · [L315–320](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/02-kv-cache-fundamentals.md#L315-L320)）<br>
  10K 系统提示与 5K 检索结果只列长度，未展示重复材料是否连续。并列两次请求，固定系统提示，调换检索结果首块，标注普通前缀失配点及余下计算区。

<a id="p10"></a>

### 10　从 vLLM 的一个调度步理解 UCM

**修订稿**　[从 vLLM 的一个调度步理解 UCM](../../content/ucm/00-prerequisites/03-vllm-architecture.md) · 1 张时序图、1 张独立 SVG

原审查 P1 · 正文 · 理解基础原理

**新增命中的 256 个位置写到哪里？**

- **现状**　[L34](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/03-vllm-architecture.md#L34) 的块长为 128，[L40–48](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/03-vllm-architecture.md#L40-L48) 缩为 16，SVG 中物理块为 3、7、1，字典却用 5、12、3，无法继续追踪。
- **改法**　先区别逻辑序号和物理号，用同一张三块表贯穿调度与寻址。保留 16 的小例时同步改字典并注明换算范围。
- **验收**　按块长 16、物理表 3、7、1 算出零起点位置 44 对应块 1、块内偏移 12。　同读 [在 UCMConnector 中找到实际执行的路径](#p32)

- **图 10.01 · P1 修改**　开篇 · 从 vLLM 的一个调度步理解 UCM · 本地查完之后，外部命中怎样进入一次调度（时序 SVG · [L8–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/03-vllm-architecture.md#L8-L32) · 5 步 · 17.92 / 13.88 px）<br>
  只画查找和启动加载，没有带回新增长度及数据就绪。补本地返回 128、外部返回 256，元数据附目标块，最后加就绪后消费，标明哪些回调在调度侧。
- **图 10.02 · P1 修改**　分清逻辑序号与物理块号 · 连续的 token 怎样落到分散的设备块（独立 SVG · [L41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/03-vllm-architecture.md#L41) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/ucm-physical-slot.svg) · 3 步 · 23.17 / 11.72 px）<br>
  三帧体现非连续块，但没把箭头落到一格具体地址。保留物理块 3、7、1，末帧放大第 3 块并圈第 13 格，写出 44÷16 的商和余数。

<a id="p11"></a>

### 11　GPU/CPU 内存层级与数据传输

**修订稿**　[GPU/CPU 内存层级与数据传输](../../content/ucm/00-prerequisites/04-memory-hierarchy.md) · 1 张 Mermaid、1 张时间轴

原审查 P0 · 正文 · 理解基础原理

**下一层的复制能遮住多少等待时间？**

- **现状**　[L315](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L315) 的 `Cache|DS3FS` 与 v0.9.1 [注册名](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/store/pipeline/connector.py#L413) 大小写不同，[工厂](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/store/pipeline/connector.py#L83-L103) 按原名查找，照抄会找不到组合。[L78–89](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L78-L89) 权重给出 35 GB 未说明精度或分片，[L184–192](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L184-L192) 多种路径的带宽与延迟也未写测量条件。
- **改法**　改为 `Cache|Ds3fs`，再讲一个块从 Host 到设备的条件，用六时隙算例解释重叠。硬件数字移到带型号、方向、来源的附表，分离示意与实测。
- **验收**　能说明六格缩至五格的原因，以及为什么单层代码没有演示两层重叠。　同读 [一次设备与主机之间的 KV 复制](#p38)

- **图 11.01 · P2 重绘**　1.1 层级结构（Mermaid · graph · [L21–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L21-L41) · 4.78 / 2.18 px）<br>
  层级框把不同作用域的容量与固定延迟并列，容易将寄存器也理解为可选缓存后端。画设备、主机、文件三个边界，设备内部缓存缩进，只把可由软件搬运的路径连到 KV。
- **图 11.02 · P3 合并**　2.1 HBM 特性（Mermaid · graph · [L59–74](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L59-L74) · 13.47 / 6.13 px）<br>
  不同型号的峰值与 HBM 特性混排，和后文带宽表重复。合入设备表，给同一块大小的理论耗时列，注明带宽假设和未计开销。
- **图 11.03 · P1 重绘**　2.2 HBM 使用分配（Mermaid · pie · [L80–87](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L80-L87) · 17 / 7.75 px）<br>
  饼图分配恰好 80 GB，却缺每个扇区的推导依据。用 80 GB 容量条，先从精度与分片算单卡权重，再扣运行时与预留，显示可留给 KV 的余量。
- **图 11.04 · P2 修改**　3.1 普通内存 vs Pinned Memory（Mermaid · graph · [L94–113](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L94-L113) · 16 / 7.41 px）<br>
  10 和 25 GB/s 像固定保证，没有指明多出的复制发生在哪。上下两路沿同一总线，普通路径标暂存区，固定内存路径标 DMA 源，删去无条件速率。
- **图 11.05 · P2 修改**　4.1 PCIe 传输 · 主机上一个 KV 块怎样到达 GPU（时序 SVG · [L144–164](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L144-L164) · 4 步 · 17.92 / 13.88 px）<br>
  已经画出提交与等待，读者还需要辨认两端内存的使用期限。固定源块 H0 和目的 D0，发起至完成保持源区占用，完成后分别标允许复用与可消费。
- **图 11.06 · P1 重绘**　4.2 NVLink（多 GPU）（Mermaid · graph · [L170–182](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L170-L182) · 8.99 / 4.09 px）<br>
  四卡环与孤立的 PCIe 方框无法比较相同端点，600 与 32 的方向口径不明。以两块卡为端点分别画两种可用路径，在图下注明链路数和单向或双向带宽，未知值留待核实。
- **图 11.07 · P2 合并**　5.1 同步 vs 异步传输 · 异步复制期间主线程在做什么（时序 SVG · [L197–217](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L197-L217) · 4 步 · 17.92 / 13.88 px）<br>
  标题要比较同步和异步，步骤只展示异步。并入下一图，额外给主线程一行，标出同步返回与异步提交返回的不同位置。
- **图 11.08 · P2 保留**　5.2 计算与传输重叠 · 复制下一层的 KV 时，计算流可以做什么（时间轴 SVG · [L223–245](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L223-L245) · 4 步 · 20.57 / 10.41 px）<br>
  时隙和空白已明确揭示未能隐藏的等待，缺一眼可见的串行基准。保留两条流和游标，在上方加六格串行参照，在第五格结尾括出省下的一格。
- **图 11.09 · P2 修改**　6.1 存储层级设计（Mermaid · graph · [L273–300](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L273-L300) · 7.3 / 3.32 px）<br>
  固定层次容易暗示所有管线都逐层经过相同介质。画 Host 命中和未命中两路，后者才访问 POSIX，给挂载点附本地或共享说明。
- **图 11.10 · P0 修改**　6.2 Pipeline Store 组合（文本示意 · [L306–317](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L306-L317)）<br>
  三条路径中的 Cache|DS3FS 大小写与版本注册名不一致，易当作可直接复制的配置。按注册名列 Cache|Ds3fs，给两条 Cache|Posix 路径分别标挂载位置，后端服务条件单列。
- **图 11.11 · P1 修改**　7.1 批量传输 · 四次小传输怎样共用一次提交（状态 SVG · [L323–348](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L323-L348) · 3 步 · 17.91 / 15.11 px）<br>
  标题说批量提交，L322 却称合并成大传输，容易误读为地址连续。保留 A 至 D 四个不连续地址，仅用括号将四个描述符归入同一提交，分别标调用数和字节数。
- **图 11.12 · P2 重绘**　7.2 预取（Prefetch） · 预取怎样赶在模型前向之前（时序 SVG · [L351–371](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L351-L371) · 4 步 · 17.92 / 13.88 px）<br>
  只给成功时序，发起早不代表能及时到达。在同一消费时刻对照 B 早到和晚到，给晚到区间标等待，注明为原理示意。
- **图 11.13 · P1 修改**　7.3 零拷贝（Zero-Copy）（Mermaid · graph · [L374–384](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/00-prerequisites/04-memory-hierarchy.md#L374-L384) · 8.06 / 3.67 px）<br>
  存储直连 GPU 的单箭头隐去了设备和后端前提。先圈出前一路被省掉的中间缓冲，再说明哪些数据仍需移动，将可用条件链接到具体后端。

<a id="p12"></a>

## 12　存储层

**修订稿**　[存储层](../../content/ucm/02-storage/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**查到的块为什么还要读？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/_index.md#L9) 将选后端放在入口，第一次看 Store 的读者还缺一次读写经历。
- **改法**　用文字先指向两块 POSIX 演示，再按接口、组装、共享、排障分流。
- **验收**　能分别找到返回下标与实际读回的代码。　同读 [POSIX 后端怎样定位并读写一个缓存块](#p15)

<a id="p13"></a>

### 13　存储抽象层设计

**修订稿**　[存储抽象层设计](../../content/ucm/02-storage/01-storage-abstraction.md) · 1 张时序图、3 张状态图

原审查 P1 · 正文 · 追踪读写

**一次调用返回的是数据还是任务？**

- **现状**　[L51](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L51) 介绍通用 check、commit，[L155](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L155)、227 才交代旧 Mooncake 适配器的特殊行为。新手容易把旧回调套到 [L231](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L231) 的 V1 路径。
- **改法**　先沿 V1 走查找、加载、等待，再用对照表列旧适配器的键与可见性。将任务例子集中到同一节。
- **验收**　能解释 A、缺口、C 的返回下标 0，以及某次 wait 失败时不得消费目标。　同读 [从一次外部命中定位 Store 故障](#p19)

- **图 13.01 · P3 删除**　1.1 设计目标（Mermaid · mindmap · [L21–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L21-L36) · 13.12 / 5.96 px · 浅色节点需查对比度）<br>
  统一性、可插拔等标签无法判断哪一层实际工作。换成调度方查什么、执行方交什么、后端返回什么的三行表，去掉缺少演示的运行时切换。
- **图 13.02 · P2 保留**　2.2 两个接口和原生管线（Mermaid · flowchart · [L55–61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L55-L61) · 10.73 / 4.88 px）<br>
  两套工厂并排能区分入口，但两端操作契约不明显。在 Mooncake 旁标 offset，在管线旁标 shard_index，均以读 A 为例，指向各自等待方式。
- **图 13.03 · P2 保留**　3.1 lookup - 查询操作 · 逐块存在与连续前缀的返回值（状态 SVG · [L69–94](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L69-L94) · 3 步 · 17.91 / 15.11 px）<br>
  A、缺口、C 正好暴露逐块与连续两种语义。末帧并列真、假、真及最后连续下标 0，再标能跳过 1 块，避免把下标当块数。
- **图 13.04 · P1 修改**　3.2 load - 加载操作 · load 返回任务到目的块可用（时序 SVG · [L102–122](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L102-L122) · 4 步 · 17.92 / 13.88 px）<br>
  任务返回和数据写入之间缺少目标是否可读的标记。给目的槽加占用线，提交返回只出现任务 T，成功等待后才点亮槽，失败分支保留不可用。
- **图 13.05 · P2 修改**　3.3 dump - 保存操作 · 从设备块写出一份 KV（时序 SVG · [L131–151](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L131-L151) · 4 步 · 17.92 / 13.88 px）<br>
  只画写出顺序，没有强调正在复制时谁还持有源地址。用同一源块 A 贯穿 worker 与后端，复制完成和源缓冲可释放分开标注，按实际管线确认时点。
- **图 13.06 · P2 保留**　3.4 commit - 提交操作 · Mooncake 后端何时能读到新写入的 A（状态 SVG · [L157–182](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L157-L182) · 3 步 · 17.91 / 15.11 px）<br>
  已区分 put 成功与空实现的 commit，但标题中的 A 与实际对象键不同。三帧保持键 A_0，固定读者视角显示 put 成功后可见，注明仅适用于该适配器。
- **图 13.07 · P2 合并**　4.2 任务生命周期 · 提交成功与任务完成的区别（状态 SVG · [L191–216](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L191-L216) · 3 步 · 17.91 / 15.11 px）<br>
  句柄生命周期重复加载图，却未展开 L227 的一次性收尾。将等待、取走 Future、检查结果接到加载图末尾，注明旧适配器限定，省掉重复的提交帧。
- **图 13.08 · P2 保留**　6.1 Block ID 生成 · 一块发生变化，后面的哈希也跟着变（状态 SVG · [L239–264](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/01-storage-abstraction.md#L239-L264) · 3 步 · 17.91 / 15.11 px）<br>
  第三块内容相同但父键不同是很好的反例。在两个 C 上方分别标明来自 B、R 的父摘要，连到不同块键，和逐块存在图对读。

<a id="p14"></a>

### 14　工厂怎样找到实际的 Store

**修订稿**　[工厂怎样找到实际的 Store](../../content/ucm/02-storage/02-factory-pattern.md) · 1 张时序图

原审查 P2 · 正文 · 追踪读写

**拼错两个配置名时，失败地点为什么不同？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/02-factory-pattern.md#L6) 指明两级工厂，[L28–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/02-factory-pattern.md#L28-L32) 只列搜索命令，找不到对应报错。
- **改法**　列 Store 名误拼、组合名误拼和原生库缺失三行失败证据，复用传输篇中的 Ds3fs 大小写例。
- **验收**　能按失败日志判断是否已成功导入 Python 类。　同读 [一条存储管线如何组装和执行](#p17)

- **图 14.01 · P2 修改**　开篇 · 工厂怎样找到实际的 Store（Mermaid · sequenceDiagram · [L8–18](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/02-factory-pattern.md#L8-L18) · 10.08 / 4.58 px）<br>
  builder 直返配置读取方，导入与实例化揉在一起。先画工厂载入类，再画该类构造时查组合，用两次有名称的查找和逐级返回箭头标明失败位置。

<a id="p15"></a>

### 15　POSIX 后端怎样定位并读写一个缓存块

**修订稿**　[POSIX 后端怎样定位并读写一个缓存块](../../content/ucm/02-storage/03-posix-backend.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 追踪读写

**文件读回成功能证明每次访问磁盘吗？**

- **现状**　[L39–61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/03-posix-backend.md#L39-L61) 介绍页缓存，[L65–120](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/03-posix-backend.md#L65-L120) 的主机实验只核对返回值，读者难以判断证明范围。
- **改法**　把两块实验前置，用一行观测表分清内容相同、文件系统读取和物理 I/O，把路径实现作为选读。
- **验收**　能解释 −1 到 1 代表两块命中，并说出为什么不能据此估算 GPU 首字延迟。　同读 [Host Cache 在读取和写回时的职责](#p16)

- **图 15.01 · P2 修改**　从查找到加载 · 实际示例里的两个 4 KiB 块（状态 SVG · [L12–37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/03-posix-backend.md#L12-L37) · 3 步 · 17.91 / 15.11 px）<br>
  最后连续下标是整个查询的返回值，当前只放在 A 列。把下标独立成跨列结果，末帧加两个独立目标数组的逐字节比较，明确 B 也读回。
- **图 15.02 · P1 重绘**　从页缓存看一次读回（Mermaid · graph · [L47–59](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/03-posix-backend.md#L47-L59) · 9.31 / 4.24 px）<br>
  标题讲读回，两条实线都从应用指向磁盘，且缓冲读始终经过磁盘。请求沿虚线下行，字节沿实线上行，画页缓存直接返回、未命中补页、直接读三条路径。

<a id="p16"></a>

### 16　Host Cache 在读取和写回时的职责

**修订稿**　[Host Cache 在读取和写回时的职责](../../content/ucm/02-storage/04-cache-backend.md) · 1 张时序图

原审查 P1 · 正文 · 追踪读写

**两个请求读同一分片会发起几次后端读取？**

- **现状**　[L19–45](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/04-cache-backend.md#L19-L45) 讲共享等待，[L53](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/04-cache-backend.md#L53) 改为八个分片的统计，未交代请求、块和分片如何计数。
- **改法**　用一个块拆两片，记录两次请求、共同填充和各自复制，后接指标篇说明统计单位。
- **验收**　能指出同一份未就绪缓冲由谁填充，两次设备复制为何不必有两次下层读取。　同读 [怎样从指标区分 HBM、UCM 和存储读取](#p39)

- **图 16.01 · P1 修改**　谁发起下层读，谁等同一份数据 · 两个加载任务同时需要同一份 shard（时序 SVG · [L21–45](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/04-cache-backend.md#L21-L45) · 5 步 · 17.92 / 13.88 px）<br>
  图注写 A 发起读取，箭头起于 Host 缓冲，末尾只交代 B 的去向。将发起者标作 A 的加载队列，ready 后画 A、B 各自复制到 D0、D1，一次后端读取与两个目的槽同时可见。

<a id="p17"></a>

### 17　一条存储管线如何组装和执行

**修订稿**　[一条存储管线如何组装和执行](../../content/ucm/02-storage/05-pipeline-composition.md) · 1 张状态图

原审查 P1 · 正文 · 追踪读写

**同一条管线为何会有两条读路径？**

- **现状**　[L16–18](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/05-pipeline-composition.md#L16-L18) 讲任务，[L32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/05-pipeline-composition.md#L32) 列多个组合名，缺从配置到命中分支的例子。
- **改法**　承接工厂篇，用 Host 已有 A、文件持有 B 演示一次混合读取，其他组合移至参考表。
- **验收**　可列出 A、B 分别等待的动作和目标地址。　同读 [工厂怎样找到实际的 Store](#p14)

- **图 17.01 · P1 重绘**　开篇 · 一条存储管线如何组装和执行（Mermaid · flowchart · [L8–12](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/05-pipeline-composition.md#L8-L12) · 16 / 7.7 px）<br>
  双向线无法区分查询、数据和等待，容易以为双层每次都走。按 A、B 两行画实际路径，A 从 Host 起，B 从文件起，两路最终在设备可读处分开打勾。

<a id="p18"></a>

### 18　多实例怎样访问共享 KV 存储

**修订稿**　[多实例怎样访问共享 KV 存储](../../content/ucm/02-storage/06-distributed-backends.md) · 1 张状态图

原审查 P1 · 正文 · 追踪读写

**两台机器怎么证明共享成功？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/06-distributed-backends.md#L6)、17 要求相同命名空间，但没有给出同路径名指向不同本地目录这一对照。
- **改法**　补双机小图，A、B 分别连接本地目录和同一共享挂载，固定模型和块键，B 保持冷启动，直传另链 Mooncake。
- **验收**　能区分 A 自己二次命中、B 读到 A 的数据、P/D 同请求交接。　同读 Mooncake · [同一批 KV 块的两条路径](06-mooncake.md#p14)

<a id="p19"></a>

### 19　从一次外部命中定位 Store 故障

**修订稿**　[从一次外部命中定位 Store 故障](../../content/ucm/02-storage/07-storage-debug.md) · 正文与表格

原审查 P2 · 正文 · 追踪读写

**存在性为真、假、真时先查哪一步？**

- **现状**　[L26–29](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/02-storage/07-storage-debug.md#L26-L29) 排障分支清楚，尚缺把异常映射到实际观测行的样本。
- **改法**　保留清单，表中补同一次 lookup、下标、load 字节和前向起点，配置类故障跳转部署排障页，无需画流程树。
- **验收**　能说明第三块存在为何不允许跳过第二块。　同读 [用一次请求定位集成问题](#p36)

<a id="p20"></a>

## 20　稀疏注意力与模型增强

**修订稿**　[稀疏注意力与模型增强](../../content/ucm/03-sparse-attention/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**哪些方法改变读取集合，哪些改变位置计算？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/_index.md#L9) 把选块与位置增强放在同一段，没有先分问题。
- **改法**　加两列入口表，按少读历史、位移复用、改变距离分组，然后链接支持矩阵。
- **验收**　要处理移位文档时能直接找到 Blend。　同读 [稀疏方法的选择、块集合与输出对照](#p29)

<a id="p21"></a>

### 21　稀疏注意力理论基础

**修订稿**　[稀疏注意力理论基础](../../content/ucm/03-sparse-attention/01-sparse-fundamentals.md) · 2 张状态图

原审查 P1 · 正文 · 稀疏算法进阶

**从四个候选中保留两个，少算和少读分别是多少？**

- **现状**　[L137–148](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L137-L148) 的 n² 与 k 缺少共同计量单位，[L150](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L150) 已改成单个 query。[L190–224](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L190-L224) 又把位置方法与检索方法并列。
- **改法**　由单个 query 的 A 到 D 例子起步，分清每行保留 k、整段 n 行和实际按块搬运。最后讨论检索代价和误删风险。
- **验收**　能算出四行每行两个候选共八个分数，并解释选择开销仍在。　同读 [Transformer 与注意力机制基础](#p08)

- **图 21.01 · P2 合并**　1.1 标准注意力的问题（Mermaid · graph · [L21–38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L21-L38) · 13.96 / 6.35 px）<br>
  计算平方增长与缓存线性增长均用同样框，规模差异看不见。与计算量图合成 n 为 4、8 的矩阵和单列存储条，注明按完整矩阵计数。
- **图 21.02 · P1 修改**　1.2 稀疏注意力的核心洞察（Mermaid · graph · [L48–65](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L48-L65) · 11.28 / 5.13 px）<br>
  “大多数权重接近 0”没有显示例外，容易当作普遍保证。给一行集中和一行均匀的归一化权重，标记同样只留两项后舍弃的质量。
- **图 21.03 · P2 保留**　2.1 局部注意力（Local Attention）（文本示意 · [L73–86](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L73-L86)）<br>
  对角带能看到窗口随行移动，“大小 2”是否包括自身还须数格。圈出 T8 只读 T7、T8 并写明“含自身共 2 格”，与下方多保留 T1 的示意对照。
- **图 21.04 · P2 修改**　2.2 Sink Token（锚点 Token）（文本示意 · [L92–97](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L92-L97)）<br>
  字符箭头依赖空格对齐，1 易被理解成实际概率。改成八格布尔掩码，分别标 T1 锚点及 T7、T8 近邻，图注明确可见不等于权重为一。
- **图 21.05 · P2 修改**　2.3 语义锚点（文本示意 · [L103–113](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L103-L113)）<br>
  “它”对北京的高权重没有层、头或模型来源。保留文本比喻，用词、候选理由两列表说明假想语义，去掉看似观测值的高低分级。
- **图 21.06 · P2 修改**　2.4 稀疏模式分类（Mermaid · mindmap · [L117–132](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L117-L132) · 14.5 / 6.59 px）<br>
  分类只有名词，看不出同一输入改变 query 后的区别。同一行历史格画固定窗口与动态两选，换 query 后只更新动态行，突出选择时机。
- **图 21.07 · P1 重绘**　3.1 减少计算（Mermaid · graph · [L137–148](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L137-L148) · 12.29 / 5.59 px）<br>
  左侧按整段 n²，右侧的 k 未注明是一行还是全图。画 4×4 全矩阵与每行亮两格的示意，写 16 对 8，注明未计因果遮蔽与选择成本。
- **图 21.08 · P2 合并**　3.2 减少内存读取 · 本步需要从内存读取哪些 KV（状态 SVG · [L150–175](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L150-L175) · 3 步 · 17.91 / 15.11 px）<br>
  先出现 B、D 的结果，分数到后文才见。接到选块图的最后一帧，单列读取字节，分开用于选择的表示和真正读到的 KV。
- **图 21.09 · P2 删除**　4.1 算法分类（Mermaid · graph · [L190–214](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L190-L214) · 14.87 / 6.76 px）<br>
  分类维度混合检索位置、缓存复用和距离外推，下方已有表。把注册名、解决的问题、是否改变可见集合加入表，并标明 GSA 与 GSAOnDevice 的注册差异。
- **图 21.10 · P1 重绘**　5.1 为什么用 Block（Mermaid · graph · [L231–243](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L231-L243) · 15.27 / 6.94 px）<br>
  只写“精细”与“碎片化”未解释整块多读多少。画八个 token 每四个成块，分别选 1、2 和 1、6，读者可数出需要一块还是两块。
- **图 21.11 · P2 保留**　5.2 Block 表示的稀疏选择 · 用分数选择两个历史块（状态 SVG · [L247–272](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L247-L272) · 3 步 · 17.91 / 15.11 px）<br>
  0.2、0.8、0.1、0.6 与预算二能验证选出 B、D。保持原列序，加分数名次和候选索引 1、3，并注明示意分不要求概率和为一。
- **图 21.12 · P2 重绘**　6.1 选择开销（Mermaid · graph · [L289–304](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/01-sparse-fundamentals.md#L289-L304) · 16 / 14.39 px）<br>
  “需要全局信息”没有量化多做了哪些事。按步骤列筛四份摘要、取两份 KV、做注意力，旁列省掉的两份读取，说明何时得不偿失。

<a id="p22"></a>

### 22　UcmSparseBase 接口设计

**修订稿**　[UcmSparseBase 接口设计](../../content/ucm/03-sparse-attention/02-base-interface.md) · 1 张时序图

原审查 P1 · 正文 · 稀疏算法进阶

**一个请求只做一次的工作和每层重复的工作各是什么？**

- **现状**　[L36–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/02-base-interface.md#L36-L54) 按进程分组，[L76–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/02-base-interface.md#L76-L100) 的生命周期将单层结束与请求释放写到一起。
- **改法**　先给一请求、两层、两轮的调用次数，再介绍基类。算法选择放到工厂篇的注册名对照。
- **验收**　能将请求状态、批次元数据和本层索引分别归到持有者。　同读 [稀疏方法的选择、块集合与输出对照](#p29)

- **图 22.01 · P3 删除**　1.1 核心设计目标（Mermaid · mindmap · [L21–34](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/02-base-interface.md#L21-L34) · 14.1 / 6.41 px）<br>
  接口、生命周期的目标树与后续钩子表重复。用钩子的输入输出替代概念树，附请求级或层级标签。
- **图 22.02 · P2 修改**　1.2 角色分离（Mermaid · graph · [L36–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/02-base-interface.md#L36-L54) · 16 / 12.73 px）<br>
  两个进程间缺少具体一次批次带走的信息。把请求号、选块预算放进跨进程箭头，缓存注册作为 worker 初始化支线。
- **图 22.03 · P1 修改**　3.1 完整生命周期 · 一次稀疏请求怎样跨越两类进程（时序 SVG · [L76–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/02-base-interface.md#L76-L100) · 5 步 · 17.92 / 13.88 px）<br>
  时序只画一次 attention，隐藏重复边界。用外框圈两步、内框圈两层，标出完成一层后仍存活的请求状态，最后单列释放。

<a id="p23"></a>

### 23　ESA 算法详解

**修订稿**　[ESA 算法详解](../../content/ucm/03-sparse-attention/03-esa-algorithm.md) · 1 张时序图、1 张状态图

原审查 P1 · 正文 · 稀疏算法进阶

**选中两个块是否就只读两个？**

- **现状**　[L37–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/03-esa-algorithm.md#L37-L57) 还提到必留窗口，[L269–279](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/03-esa-algorithm.md#L269-L279) 又直接用 K 计成本并称长上下文最佳。
- **改法**　先算检索集合与窗口并集，分步列摘要、检索和实际读取的代价。把 4K 门槛改成需验证的工作负载假设。
- **验收**　给候选 B、D 和必留 C、D 能算出去重后三块，说明对比质量的方法。　同读 [稀疏注意力理论基础](#p21)

- **图 23.01 · P2 合并**　1.1 核心思想（Mermaid · graph · [L21–33](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/03-esa-algorithm.md#L21-L33) · 8.44 / 3.84 px）<br>
  Query 和全部块直接进入选择，看不出用于检索的轻量表示。并入后图，上层列四个摘要，下层只向入选块的原始 KV 画箭头。
- **图 23.02 · P1 重绘**　1.2 算法流程 · 一条 query 怎样找到两个历史块（时序 SVG · [L37–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/03-esa-algorithm.md#L37-L57) · 4 步 · 17.92 / 13.88 px）<br>
  标题承诺找到两个块，图里没有分数和块号可供验证。沿用基础篇四个分数，亮出 B、D，再合入窗口 C、D，标三个实际访问对象。
- **图 23.03 · P2 修改**　4.1 架构（Mermaid · graph · [L185–197](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/03-esa-algorithm.md#L185-L197) · 14.87 / 6.76 px）<br>
  队列、线程池、索引与缓存分组未显示一个结果如何对应原请求。跟一个请求号入队，带层号查询摘要，结果按原号返回，标明概念示意与实际源码入口。

<a id="p24"></a>

### 24　GSA 算法详解

**修订稿**　[GSA 算法详解](../../content/ucm/03-sparse-attention/04-gsa-algorithm.md) · 1 张状态图、1 张时间轴

原审查 P1 · 正文 · 稀疏算法进阶

**预取的候选迟到了会怎样？**

- **现状**　[L17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/04-gsa-algorithm.md#L17) 已写明本版 GSA 未注册，[L37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/04-gsa-algorithm.md#L37) 的预取描述与长代码仍可能被当成可运行配置。
- **改法**　保留[工厂中的注释](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/sparse/factory.py#L48-L54)作为阅读前提。先讲索引与供数时机，再将教学代码收进选读，实操分流到设备版。
- **验收**　能指出本版不能直接按 GSA 名创建实例，并说明预取未覆盖的等待。　同读 [GSA On-Device 实现](#p25)

- **图 24.01 · P2 修改**　1.1 核心思想（Mermaid · graph · [L23–35](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/04-gsa-algorithm.md#L23-L35) · 10.09 / 4.59 px）<br>
  预测、加载、等待没有区分上一轮工作和本轮需求。按 t 与 t+1 两列标 B 的选择和消费，给 t 时刻仍在算的 A 留一条并行线。
- **图 24.02 · P2 修改**　1.3 算法流程 · GSA 怎样把候选预取到 worker（时序 SVG · [L48–68](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/04-gsa-algorithm.md#L48-L68) · 4 步 · 17.92 / 13.88 px）<br>
  调度到注意力全是成功顺序，看不出完成事件的作用。候选列表和字节传输分线，读取端标到达前等待、到达后按索引访问。
- **图 24.03 · P2 合并**　3.1 架构设计（Mermaid · graph · [L128–152](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/04-gsa-algorithm.md#L128-L152) · 7.89 / 3.59 px）<br>
  队列结构图与优先级代码分离，无法看出计划何时出队。用两个计划标当前步和下一步，展示同一队列中谁先服务，再链接对应伪代码。
- **图 24.04 · P1 修改**　4.1 Gather-Scatter 模式 · 收集 K1、K3 后原块表还保留什么（状态 SVG · [L275–300](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/04-gsa-algorithm.md#L275-L300) · 3 步 · 17.91 / 15.11 px）<br>
  图到收集 K1、K3 即止，标题还包含 Scatter。保留四格下标和两条收集线，补真实回写对象和位置，若本例只收集则改题并明确不改原块表。
- **图 24.05 · P1 重绘**　8.2 延迟对比（Mermaid · graph · [L501–515](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/04-gsa-algorithm.md#L501-L515) · 16 / 16 px）<br>
  两条流程的箭头长度没有时间含义，不能解释延迟收益。共用时隙画串行与预取排程，分别标发起、完成、首次使用和暴露的等待。

<a id="p25"></a>

### 25　GSA On-Device 实现

**修订稿**　[GSA On-Device 实现](../../content/ucm/03-sparse-attention/05-gsa-on-device.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 稀疏算法进阶

**把检索放上设备究竟省了哪次往返？**

- **现状**　[L13](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/05-gsa-on-device.md#L13) 概括为避免传输，[L342–362](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/05-gsa-on-device.md#L342-L362) 才看到哈希只负责挑索引。查询、索引和实际 KV 字节容易混为一谈。
- **改法**　先以四个短哈希手算距离，再跟索引读原始值，最后讨论存放哈希的额外开销和质量对照。
- **验收**　能说出省下的查询和索引传输，并指出原始 KV 仍需读取。　同读 [GSA 算法详解](#p24)

- **图 25.01 · P2 重绘**　1.1 标准 GSA 的瓶颈（Mermaid · graph · [L21–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/05-gsa-on-device.md#L21-L36) · 11.4 / 5.18 px）<br>
  只画 CPU 路径，读者需要在脑中删去两次传输。上下对齐两条路径，以设备边界标出 D2H 的 query 和 H2D 的索引，只在 CPU 方案画跨界线。
- **图 25.02 · P1 修改**　3.2 数据流 · 设备上从哈希表示到候选索引（时序 SVG · [L342–362](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/05-gsa-on-device.md#L342-L362) · 4 步 · 17.92 / 13.88 px）<br>
  四个标签能复述动作，不能判断距离如何决定原块号。给 query 1010 与两块 1011、0101，标异或后距离 1 与 4，箭头返回第一块的实际 K、V。

<a id="p26"></a>

### 26　KVStar 怎样跨解码步检索缓存块

**修订稿**　[KVStar 怎样跨解码步检索缓存块](../../content/ucm/03-sparse-attention/06-kvstar-multistep.md) · 1 张状态图

原审查 P1 · 正文 · 稀疏算法进阶

**上一轮选中的 B 要等到什么时候才能用？**

- **现状**　[L8–12](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/06-kvstar-multistep.md#L8-L12) 引出分块边界与三个观察量，图却用两列时刻，未衔接最后一次预填充。
- **改法**　用 256 加 128 的输入例子接上第一次解码，列每一步用的集合与准备的集合。
- **验收**　能指出何时到达 384，以及 B 已提交和可消费的区别。　同读 [UcmSparseBase 接口设计](#p22)

- **图 26.01 · P1 修改**　以最后一个 prefill chunk 为边界 · 同一层的候选如何跨两个 decode 步（状态 SVG · [L14–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/06-kvstar-multistep.md#L14-L39) · 3 步 · 17.91 / 15.11 px）<br>
  异步结果到达一帧直接写 B 就绪，省去候选确定与实际换入的区别。按时间增加候选 B 返回、换入完成两格。把 t+1 的消费连到完成格，若仍未完成则标待核实的等待位置。

<a id="p27"></a>

### 27　UCM 怎样融合移位文档的 KV

**修订稿**　[UCM 怎样融合移位文档的 KV](../../content/ucm/03-sparse-attention/07-blend-algorithm.md) · 1 张状态图

原审查 P1 · 正文 · 稀疏算法进阶

**旧文档右移两个位置，修正 K 就能恢复全部上下文吗？**

- **现状**　[L6–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/07-blend-algorithm.md#L6-L16) 从同一手册跳到 RoPE 函数，没有把位置改变和上文改变分别演示。
- **改法**　补前后两条 token 带，先标移动量与 K 校正，再展示一个因新增上文需重算的候选。链接 CacheBlend 问题定义，保留实现差异。
- **验收**　能分开解释坐标校正与内容重新计算。　同读 CacheBlend · [同一份手册换了位置，KV 还能用吗？](08-cacheblend.md#p12)

<a id="p28"></a>

### 28　ReRoPE 如何处理远距离的位置差

**修订稿**　[ReRoPE 如何处理远距离的位置差](../../content/ucm/03-sparse-attention/08-rerope.md) · 1 张状态图

原审查 P1 · 正文 · 稀疏算法进阶

**相隔恰好一个窗口的位置走哪条分支？**

- **现状**　[L6–8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/08-rerope.md#L6-L8) 有严格小于条件，距离、得分与是否读取三个问题仍易混淆。
- **改法**　补 w 为 4、i 为 7 的单行示意，j 取 4、3、2，看近远路径的切换，说明仍可访问远端。
- **验收**　可判断距离 3、4、5 的分支，并与滑动窗口丢弃旧位置对比。　同读 CacheBlend · [旧 K 在新位置怎样应用 RoPE](08-cacheblend.md#p30)

<a id="p29"></a>

### 29　稀疏方法的选择、块集合与输出对照

**修订稿**　[稀疏方法的选择、块集合与输出对照](../../content/ucm/03-sparse-attention/09-sparse-debug.md) · 正文与表格

原审查 P2 · 正文 · 稀疏算法进阶

**输出不一致时从哪层往回查？**

- **现状**　[L10–13](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/03-sparse-attention/09-sparse-debug.md#L10-L13) 已列钩子，缺一份同请求的实际对照记录。
- **改法**　用表给完整与稀疏两次运行的层、候选、掩码、输出，突出第一处分歧。保留注册名检查，省去新图。
- **验收**　能把未加载算法和已加载但选错候选分开定位。　同读 [UcmSparseBase 接口设计](#p22)

<a id="p30"></a>

## 30　vLLM 集成

**修订稿**　[vLLM 集成](../../content/ucm/04-vllm-integration/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**先读正常流程还是先研究补丁？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/_index.md#L9) 从匹配跳到混合状态，缺少从普通请求进入具体实现的入口。
- **改法**　用文字导航串起接口、实现、日志三站，模型异常单列补丁支线。
- **验收**　普通命中和混合模型超时分别有明确去处。　同读 [vLLM V1 Connector 中一次命中的调用顺序](#p31)

<a id="p31"></a>

### 31　vLLM V1 Connector 中一次命中的调用顺序

**修订稿**　[vLLM V1 Connector 中一次命中的调用顺序](../../content/ucm/04-vllm-integration/01-connector-interface.md) · 1 张时序图

原审查 P1 · 正文 · 追踪引擎回调

**命中 384 个位置时为什么只需要加载 256 个？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/01-connector-interface.md#L6) 给出了数字，[L8–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/01-connector-interface.md#L8-L14) 列了接口，中间缺少按块对照的请求状态。
- **改法**　延续前置篇三块手册，表中逐行加上输入、输出和负责进程，分开全量与逐层等待。
- **验收**　能从本地 128 推到新增 256，并标出写入目标何时确定。　同读 [从 vLLM 的一个调度步理解 UCM](#p10)

- **图 31.01 · P1 重绘**　开篇 · vLLM V1 Connector 中一次命中的调用顺序（Mermaid · graph · [L16–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/01-connector-interface.md#L16-L32) · 6.9 / 3.14 px）<br>
  六个孤立动作只在角色之间连一次线，看不到具体的调用次序。用调度器、connector、worker、Store 四列，标新增长度、两块地址、load 与 ready，保存另作反向分支。

<a id="p32"></a>

### 32　在 UCMConnector 中找到实际执行的路径

**修订稿**　[在 UCMConnector 中找到实际执行的路径](../../content/ucm/04-vllm-integration/02-ucm-connector.md) · 1 张状态图

原审查 P1 · 正文 · 追踪引擎回调

**同一入口怎样决定实际使用的加载路径？**

- **现状**　[L10–13](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/02-ucm-connector.md#L10-L13) 要求进入实际对象，[L51](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/02-ucm-connector.md#L51) 才介绍构造分派。[L26](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/02-ucm-connector.md#L26) 的槽位算式也没有落到图上。
- **改法**　先看[构造分支](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/integration/vllm/ucm_connector.py#L3565-L3689)，再沿单个槽走一次加载，最后引入混合布局及 P/D 边界。
- **验收**　能给出实际类名与依据，计算位置 150 对应槽 2454，并解释它与内容键的区别。　同读 [从 0.30.0 的混合状态问题读补丁](#p35)

- **图 32.01 · P1 重绘**　为什么分配块之后才知道写到哪（Mermaid · graph · [L30–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/02-ucm-connector.md#L30-L47) · 14.15 / 6.43 px）<br>
  堆叠 Layer 0、1、N 的张量形状，读者找不到正文的物理块 19。上排标逻辑块 1 到物理块 19，放大块内偏移 22，下排在普通 K、V 两行对应处同时亮起。

<a id="p33"></a>

### 33　UCMBlendConnector 如何描述换了位置的文本块

**修订稿**　[UCMBlendConnector 如何描述换了位置的文本块](../../content/ucm/04-vllm-integration/03-blend-connector.md) · 1 张状态图

原审查 P1 · 正文 · 追踪引擎回调

**文档移动后哪些块已由普通前缀覆盖？**

- **现状**　[L10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/03-blend-connector.md#L10) 把位置差和重叠裁剪连写，图只演示加法，易把同一位置统计两次。
- **改法**　先讲同一 M0 的新旧位置，再单设一例展示已覆盖块从两端列表一起裁掉。与 Blend 原理篇共享手册示例。
- **验收**　能算出位移 256，并解释裁掉一整块后剩余块的位移不变。　同读 [UCM 怎样融合移位文档的 KV](#p27)

- **图 33.01 · P1 修改**　跟踪一个位移 · 新位置与旧位置如何得到块位移（状态 SVG · [L12–37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/03-blend-connector.md#L12-L37) · 3 步 · 17.91 / 15.11 px）<br>
  第二、三帧数值完全一样，仅高亮 M0，结论“两块均为 +256”无法直接读出。补一行新减旧，两个格都写 +256。末帧灰掉假设已覆盖的 M0，保留 M1 两个起点。

<a id="p34"></a>

### 34　UCM 的启动补丁如何选择版本

**修订稿**　[UCM 的启动补丁如何选择版本](../../content/ucm/04-vllm-integration/04-monkey-patching.md) · 1 张时序图

原审查 P2 · 正文 · 追踪引擎回调

**设置了环境变量，为什么某个 worker 仍没进入补丁？**

- **现状**　[L6–21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/04-monkey-patching.md#L6-L21) 介绍引擎版本和导入时机，[L47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/04-monkey-patching.md#L47) 另提解释器差异，易把 API 端成功当成全部成功。
- **改法**　先画两进程的启动条件，再分别核对解释器、版本目录和导入结果，稀疏开关另列。
- **验收**　能区分未加载 .pth、版本不匹配和补丁已装但分支未执行。　同读 [从 0.30.0 的混合状态问题读补丁](#p35)

- **图 34.01 · P2 修改**　首次导入 vLLM 时如何装入补丁 · 首次 import vLLM 时补丁在哪里生效（时序 SVG · [L23–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/04-monkey-patching.md#L23-L43) · 4 步 · 17.92 / 13.88 px）<br>
  只有成功路径，未说明找到模块和实际执行补丁之间的门槛。保留首次导入顺序，在原模块定义后用条件框标启用、平台和版本，未满足时沿原路径返回。

<a id="p35"></a>

### 35　从 0.30.0 的混合状态问题读补丁

**修订稿**　[从 0.30.0 的混合状态问题读补丁](../../content/ucm/04-vllm-integration/05-patch-anatomy.md) · 1 张状态图

原审查 P1 · 正文 · 追踪引擎回调

**相同的等待超时，怎样区分调度标志和数据归属问题？**

- **现状**　[L6–18](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/05-patch-anatomy.md#L6-L18) 连续引入两种故障，[L28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/05-patch-anatomy.md#L28) 又要求认识共享与私有状态，前置知识负担集中。
- **改法**　补两张小对照，左边是一步同步标志前后，右边是两 rank 的共享 MLA 和各自私有段。算子 hook 另作深入阅读。
- **验收**　能根据缺失的是调度标志还是某个 rank 的数据段选对检查点。　同读 [在 UCMConnector 中找到实际执行的路径](#p32)

<a id="p36"></a>

### 36　用一次请求定位集成问题

**修订稿**　[用一次请求定位集成问题](../../content/ucm/04-vllm-integration/06-integration-debug.md) · 正文与表格

原审查 P2 · 正文 · 追踪引擎回调

**哪项证据说明回填没有走到 worker？**

- **现状**　标题说一次请求，[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/06-integration-debug.md#L6) 要两次，[L22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/04-vllm-integration/06-integration-debug.md#L22) 还要求重算对照，读者易少做准备。
- **改法**　先列预热写入、目标请求、重算对照的作用，再给同一请求号下四个回调的记录表，沿用接口篇图。
- **验收**　能指出查询成功但元数据未下发时的最早缺口。　同读 [从一次外部命中定位 Store 故障](#p19)

<a id="p37"></a>

## 37　传输、指标与日志

**修订稿**　[传输、指标与日志](../../content/ucm/05-shared-infrastructure/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**计数器和请求日志各能回答什么？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/_index.md#L9) 提了三个时刻，链接仅指向传输和分层计数。
- **改法**　加日志篇与超时检查入口，文字区分一次请求的事件和一个窗口的聚合量。
- **验收**　能找到按 rank 查单次失败的方法。　同读 [把日志对应到请求、worker 和缓存块](#p40)

<a id="p38"></a>

### 38　一次设备与主机之间的 KV 复制

**修订稿**　[一次设备与主机之间的 KV 复制](../../content/ucm/05-shared-infrastructure/01-transport-layer.md) · 1 张状态图

原审查 P1 · 正文 · 分析指标与日志

**异步复制前等什么，复制后又等什么？**

- **现状**　[L6–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/01-transport-layer.md#L6-L32) 以回填为主，[L42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/01-transport-layer.md#L42) 切到写出，若沿用同一方向会弄错源、目的缓冲。
- **改法**　用同一块画 H2D、D2H 两条镜像路径，分别给出谁生产、谁消费、何时可复用，跨 rank 例留到末尾。
- **验收**　能解释写出为什么先等计算，回填为什么由计算等复制。　同读 [Host Cache 在读取和写回时的职责](#p16)

- **图 38.01 · P1 修改**　开篇 · 一次设备与主机之间的 KV 复制 · 每个阶段谁能读这块内存（时序 SVG · [L8–28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/01-transport-layer.md#L8-L28) · 4 步 · 17.92 / 13.88 px）<br>
  标题问谁能读，参与者却是存储、缓冲和流，缓冲何时只许写未显式出现。加源、目标两条占用带，把提交、完成、模型首次读取投到其上，源复用另标条件。

<a id="p39"></a>

### 39　怎样从指标区分 HBM、UCM 和存储读取

**修订稿**　[怎样从指标区分 HBM、UCM 和存储读取](../../content/ucm/05-shared-infrastructure/02-metrics-observability.md) · 1 张状态图

原审查 P2 · 正文 · 分析指标与日志

**同一批外部命中为什么既是 25% 又是 50%？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/02-metrics-observability.md#L6) 例子很好，[L25](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/02-metrics-observability.md#L25) 提到汇集延迟，[L28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/02-metrics-observability.md#L28) 示例没抓总查询量，读者难复算两种比例。
- **改法**　补一条 1024 格等比例分段条及抓取前后表，注明输入、实际查询候选与载入字节的不同来源，链接快速开始。
- **验收**　能算 256÷1024 和 256÷512，说明空闲抓取不能单独证明异步任务结束。　同读 [用两次请求验证 vLLM 外部前缀缓存](#p06)

<a id="p40"></a>

### 40　把日志对应到请求、worker 和缓存块

**修订稿**　[把日志对应到请求、worker 和缓存块](../../content/ucm/05-shared-infrastructure/03-logging-system.md) · 正文与表格

原审查 P2 · 正文 · 分析指标与日志

**怎样从交错日志中挑出一条请求？**

- **现状**　[L8–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/03-logging-system.md#L8-L14) 只有设置环境变量的命令，没有展示跨进程对齐结果。
- **改法**　给两条带进程和 rank 的脱敏真实日志或显式标注示意的记录表，展示按请求号过滤，缺字段时说明关联限制，无需图。
- **验收**　能定位某次 lookup 后同一 worker 的 load，排除另一请求。　同读 [区分日志、连接器和存储层问题](#p41)

<a id="p41"></a>

### 41　区分日志、连接器和存储层问题

**修订稿**　[区分日志、连接器和存储层问题](../../content/ucm/05-shared-infrastructure/04-infrastructure-debug.md) · 文字与示例

原审查 P1 · 正文 · 分析指标与日志

**收到写完成通知足以证明物理落盘吗？**

- **现状**　[L11](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/05-shared-infrastructure/04-infrastructure-debug.md#L11) 用完成通知记录落盘，读者容易把任务成功、可读和断电持久性等同。
- **改法**　按实际后端契约列出可确认的阶段，持久性语义待核实，缺少保证时只写任务完成。保留四步排查表并链接 Store 篇。
- **验收**　能解释为何 Host 命中且没有文件读仍可能完全正常。　同读 [怎样从指标区分 HBM、UCM 和存储读取](#p39)

<a id="p42"></a>

## 42　部署、测量与排障

**修订稿**　[部署、测量与排障](../../content/ucm/06-engineering-practice/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**如何从版本选择走到可比较的实验？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/06-engineering-practice/_index.md#L9) 从发行矩阵直达性能，漏掉配置核对和故障退出条件。
- **改法**　用文字列环境、有效配置、正确读回、性能对照四站，失败时转排障。
- **验收**　不会在读回尚未证实时开始比较提速。　同读 [按推理引擎、设备和 Python ABI 部署](#p43)

<a id="p43"></a>

### 43　按推理引擎、设备和 Python ABI 部署

**修订稿**　[按推理引擎、设备和 Python ABI 部署](../../content/ucm/06-engineering-practice/01-deployment-guide.md) · 正文与表格

原审查 P2 · 正文 · 部署与排障

**装对 wheel 后还需验证哪些层？**

- **现状**　[L17–21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/06-engineering-practice/01-deployment-guide.md#L17-L21) 只演示 pip 与 import，[L23](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/06-engineering-practice/01-deployment-guide.md#L23) 后才提容器文件和原生运行时。
- **改法**　把安装、后端加载、读写成功做成三行验收表，CUDA 命令与其他引擎各自入口分开，不再增加架构图。
- **验收**　能说明导入成功覆盖哪一层，选择相应设备的检查入口。　同读 [用两次请求验证 vLLM 外部前缀缓存](#p06)

<a id="p44"></a>

### 44　Connector 与存储后端分别读取哪些配置

**修订稿**　[Connector 与存储后端分别读取哪些配置](../../content/ucm/06-engineering-practice/02-configuration-reference.md) · 正文与表格

原审查 P1 · 正文 · 部署与排障

**参数应该放在启动 JSON 还是 YAML 的哪一层？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/06-engineering-practice/02-configuration-reference.md#L6)、20–22 将入口、容量、逐层开关分散说明，容易把 use_layerwise 放进后端配置。
- **改法**　补带缩进的最小配置块，用注释标出各自读取者，链接工厂与完整示例即可。
- **验收**　可把 use_layerwise、posix_io_engine、UCM_CONFIG_FILE 各放回正确层次。　同读 [工厂怎样找到实际的 Store](#p14)

<a id="p45"></a>

### 45　把外部缓存收益拆成命中、传输和计算

**修订稿**　[把外部缓存收益拆成命中、传输和计算](../../content/ucm/06-engineering-practice/03-performance-tuning.md) · 1 张时间轴

原审查 P1 · 正文 · 部署与排障

**外部命中更多时首字仍变慢，应先测什么？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/06-engineering-practice/03-performance-tuning.md#L6) 要求三组负载，[L17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/06-engineering-practice/03-performance-tuning.md#L17) 直接给外部基准，缺少证明各组热度的原始计数。
- **改法**　补三行共轴图，分别画排队、实际暴露的读等待与剩余前向。先用指标核实三组来源，再列出处明确的他人结果。
- **验收**　能判断一次 8 ms 读取中若 5 ms 已重叠，关键路径上仅余 3 ms 等待。　同读 [怎样从指标区分 HBM、UCM 和存储读取](#p39)

<a id="p46"></a>

### 46　沿着缓存读写路径定位问题

**修订稿**　[沿着缓存读写路径定位问题](../../content/ucm/06-engineering-practice/04-troubleshooting.md) · 正文与表格

原审查 P2 · 正文 · 部署与排障

**同样没看到外部读，问题发生在哪一段？**

- **现状**　[L8–20](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/06-engineering-practice/04-troubleshooting.md#L8-L20) 是四种症状，排查命令放在 [L24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/06-engineering-practice/04-troubleshooting.md#L24) 之后，与 Store 和集成调试的分工不清。
- **改法**　改成症状、第一份证据、下一页的索引表，区分导入失败、设备全命中、已查到未加载和加载慢，复用现有图。
- **验收**　能将提交失败和等待阶段失败导向不同检查项。　同读 [用一次请求定位集成问题](#p36)

<a id="p47"></a>

## 47　设计决策

**修订稿**　[设计决策](../../content/ucm/07-design-decisions/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**如何判断一次缓存复用值得做？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/07-design-decisions/_index.md#L9) 已列 token、字节与等待，缺比较基准。
- **改法**　保留三个问题，补与同请求全部重算比较的文字入口，再分流至成本取舍与升级。
- **验收**　能为每项成本指定观测单位。　同读 [缓存容量、质量与运行时间的取舍](#p49)

<a id="p48"></a>

### 48　从代码看 UCM 的集成、缓存键和异步接口

**修订稿**　[从代码看 UCM 的集成、缓存键和异步接口](../../content/ucm/07-design-decisions/01-architecture-decisions.md) · 正文与表格

原审查 P2 · 正文 · 评估取舍

**相同文字在什么情况下必须使用不同的缓存键？**

- **现状**　[L14–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/07-design-decisions/01-architecture-decisions.md#L14-L16) 先列大量哈希字段，图像变化这个关键反例靠后，其他小节又复述前文接口。
- **改法**　先用两条文本相同图像不同的请求，复用哈希链图并标首处分叉。接口改成取舍与源码链接表，无须另画。
- **验收**　能区分缓存命名空间差异和序列中段内容差异的影响。　同读 [存储抽象层设计](#p13)

<a id="p49"></a>

### 49　缓存容量、质量与运行时间的取舍

**修订稿**　[缓存容量、质量与运行时间的取舍](../../content/ucm/07-design-decisions/02-tradeoffs-analysis.md) · 正文与表格

原审查 P1 · 正文 · 评估取舍

**省下多少计算才能抵消读取代价？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/07-design-decisions/02-tradeoffs-analysis.md#L6)、14 讨论取舍，[L18](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/07-design-decisions/02-tradeoffs-analysis.md#L18) 给出九成 HBM 命中，缺把这些条件合起来的算例。
- **改法**　加一张收支表，比较节约 6 ms 计算而新增 3 或 8 ms 暴露等待的两种示意，再列稀疏质量门槛。
- **验收**　能得出分别快 3 ms、慢 2 ms，且无法单靠命中率判胜负。　同读 [把外部缓存收益拆成命中、传输和计算](#p45)

<a id="p50"></a>

### 50　从发布记录跟踪 UCM 的演进

**修订稿**　[从发布记录跟踪 UCM 的演进](../../content/ucm/07-design-decisions/03-future-roadmap.md) · 正文与表格

原审查 P2 · 正文 · 评估取舍

**如何判断升级后某个功能仍在支持范围内？**

- **现状**　[L8–10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/ucm/07-design-decisions/03-future-roadmap.md#L8-L10) 并列 UCM 和引擎版本号，初学者容易将不同产品的版本当成一条时间线。
- **改法**　用版本、引擎、芯片、模型、特性和验证记录的矩阵替代时间图，已发布修复回链补丁分析。
- **验收**　能分别查出可安装组合与特性验证范围，标记未验证的组合。　同读 [按推理引擎、设备和 Python ABI 部署](#p43)
