# FlashAttention 文章与配图审查

[返回修订总览](README.md) · 修订 43 页，含原 P0 6 页 · 现有 18 张 Mermaid、42 张 SVG，共 156 个 SVG 步骤。

先在纸上算出同一行注意力，再研究怎样分块省去中间矩阵。核对算法时固定可见范围、数据类型和循环次序。按本站的 FA2 v2.8.3.post2、FA3 Hopper 与 FA4 预览源码分开读，不能把一代的限制沿用到另一代。

**初读顺序**　[标准 Attention 机制 - 理论基础](#p08) → [Online Softmax 算法详解](#p12) → [Flash Attention 核心理论](#p10) → [分块策略与调度](#p13) → [因果遮蔽与 Masking](#p31)

**深入阅读**　[Python API 参考](#p23) → [前向调用链追踪](#p27) → [前向内核实现解析](#p19) → [KV Cache 与推理优化](#p32) → [性能测试](#p39)

**本栏目录**　[栏目入口](#p01) · [扬帆起航](#p02) · [理论基础](#p07) · [核心算法](#p11) · [CUDA 内核解析](#p16) · [Python API](#p22) · [代码链路追踪](#p26) · [高级特性](#p30) · [使用教程](#p35) · [附录](#p40)

**原 P0 对照**　[Flash Attention 核心理论](#p10) · [GPU 编程基础与 Hopper 架构](#p17) · [因果遮蔽与 Masking](#p31) · [KV Cache 与推理优化](#p32) · [性能测试](#p39) · [常见问题](#p43)

以下记录保留修订前的标题、问题与原图编号，供逐项核对。每页的“修订稿”链接打开当前正文，行号和图源回到审查时的提交。字号是旧图在桌面和手机正文栏的估算中位数，单位为 px。原图合并、改画或改成表格后不再沿用旧编号。参见[复核方法](README.md#checks)。

<a id="p01"></a>

## 01　Flash Attention

**修订稿**　[Flash Attention](../../content/flashattention/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**只想理解原理，是否需要先装 CUDA 包？**

- **现状**　[L10–19](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/_index.md#L10-L19) 把手算、安装和源码放在同一表格，三代版本限定留到最后。
- **改法**　将版本说明与对应路线相邻，入口表标明纯手算、需要设备和只读源码，表格足够。
- **验收**　无需安装即可从首页进入两块数据的手算例子。　同读 [Online Softmax 算法详解](#p12)

<a id="p02"></a>

## 02　扬帆起航

**修订稿**　[从原理到运行](../../content/flashattention/00-overview/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**第一次使用和已有模型排查该走哪条路？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/_index.md#L9) 给两条操作路线，却未给从原理入门的读者入口。
- **改法**　保留已有链接，另加一行 32 MiB 内存例子与手算入口，用文字即可。
- **验收**　能按是否已有运行环境选中合适文章。　同读 [Flash Attention 快速上手指南](#p06)

<a id="p03"></a>

### 03　Overview

**修订稿**　[FlashAttention 阅读路线与目录](../../content/flashattention/00-overview/overview.md) · 正文与表格

原审查 P2 · 导读 · 选读与导航

**怎样从读懂一行注意力走到定位实际内核？**

- **现状**　[L11–75](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/overview.md#L11-L75) 整张图按目录单线串起九章，[L79](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/overview.md#L79) 起又列同一目录，开头的快速上手路线反被埋没。
- **改法**　按验证结果、理解原理、追踪内核、优化推理四个任务组织，保留一份目录，标题改为中文。
- **验收**　能直接从已有 profile 跳到对应实现，无需翻完整目录。　同读 [标准 Attention 机制 - 理论基础](#p08)

- **图 03.01 · P2 删除**　文档总览（Mermaid · graph · [L11–75](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/overview.md#L11-L75) · 16 / 15.87 px）<br>
  三十余篇章名没有可执行的选择条件，且下方已有链接目录。以四行可点击路线表替代，标起点、验证结果与下一篇。

<a id="p04"></a>

### 04　Flash Attention 项目全景介绍

**修订稿**　[Flash Attention 项目全景介绍](../../content/flashattention/00-overview/01-project-introduction.md) · 1 张状态图

原审查 P2 · 正文 · 初次使用

**长度 4096 时具体省下的内存是什么？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/01-project-introduction.md#L8) 先列四代工作，[L19](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/01-project-introduction.md#L19) 才给出单头 32 MiB，容易把中间矩阵容量误认为全部节省量。
- **改法**　前移数字例子，补一张标准前向与分块前向的内存示意图，区分输入输出、临时块和反向统计，再讲分代。
- **验收**　可独立算出一张 FP16 分数矩阵 32 MiB，并指出仍需保存的对象。　同读 [IO 感知与 GPU 内存层次结构](#p09)

<a id="p05"></a>

### 05　Flash Attention 代码库架构全景

**修订稿**　[Flash Attention 代码库架构全景](../../content/flashattention/00-overview/02-architecture-overview.md) · 正文与表格

原审查 P1 · 正文 · 初次使用

**在 Hopper 上如何知道程序实际走了哪一代实现？**

- **现状**　[L8–24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/02-architecture-overview.md#L8-L24) 三路入口分别写函数名、模块名和函数名，终点又混合源码目录与执行机制。
- **改法**　统一按导入、调用、扩展或编译入口、源码和可观察证据组织，另列 SDPA 需查运行记录的情况。
- **验收**　给一条 import 能定位代码目录，并知道用什么事件确认命中的内核。　同读 [前向调用链追踪](#p27)

- **图 05.01 · P1 重绘**　开篇 · Flash Attention 代码库架构全景（Mermaid · flowchart · [L8–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/02-architecture-overview.md#L8-L16) · 11.63 / 5.29 px）<br>
  三条路线的终点含义不同，无法逐列对照。三行分别为 FA2、FA3、FA4，按完整函数、分发入口、目录对齐，FA4 单列编译缓存条件。

<a id="p06"></a>

### 06　Flash Attention 快速上手指南

**修订稿**　[Flash Attention 快速上手指南](../../content/flashattention/00-overview/03-quick-start.md) · 正文与表格

原审查 P2 · 正文 · 初次使用

**安装后怎样确认输出与参考实现比较的是同一个问题？**

- **现状**　[L34–52](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/00-overview/03-quick-start.md#L34-L52) 的等长算例能核对数值，不等长只提醒注意对齐，读者改 shape 后仍可能沿用 tril。
- **改法**　保留可执行示例，紧接一张 2×5 可见性小表并链接 FAQ 的显式 mask，单列 FA4 的解包方式。
- **验收**　等长例断言通过，能预测 2×5 两行各有 4 和 5 个有效位置。　同读 [基础用法](#p36)

<a id="p07"></a>

## 07　理论基础

**修订稿**　[理论基础](../../content/flashattention/01-theory/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**从标准注意力到在线归一化要先理解什么？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/_index.md#L9) 提到同一行拆两块，实际两篇示例输入不同，缺少直接跳转。
- **改法**　以文字串起单行注意力、访存和两块合并，给出每步可手算的量，不另画路线图。
- **验收**　能分辨概率归一化、内存容量和读写量三个问题。　同读 [标准 Attention 机制 - 理论基础](#p08)

<a id="p08"></a>

### 08　标准 Attention 机制 - 理论基础

**修订稿**　[标准 Attention 机制 - 理论基础](../../content/flashattention/01-theory/01-standard-attention.md) · 2 张状态图

原审查 P1 · 正文 · 推导原理

**给一行分数和 V，怎样算出最终输出？**

- **现状**　[L85–101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/01-standard-attention.md#L85-L101) 图里的分数和 V 只见于图注，末帧缺总输出，[L444–480](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/01-standard-attention.md#L444-L480) 又把大矩阵直接推到性能结论。
- **改法**　先完整手算 0 和 ln 3 对应的两项，再引入多头与空间成本，吞吐瓶颈交给 IO 章节讨论。
- **验收**　能复算 0.25×2+0.75×6=5，区分权重与加权值。　同读 [Online Softmax 算法详解](#p12)

- **图 08.01 · P1 修改**　1.4 计算流程图 · 一行打分如何变成输出（状态 SVG · [L85–101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/01-standard-attention.md#L85-L101) · 3 步 · 17.91 / 15.11 px）<br>
  标题为打分的帧只有 K 名字，输入和结果不能同屏核对。固定列为 K₀、K₁，分行显示分数、V、概率、贡献，底部常驻合计 5。
- **图 08.02 · P2 保留**　2.5 MHA / GQA / MQA 对比图 · 保持四个 Q 头，改变 KV 头数（状态 SVG · [L163–179](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/01-standard-attention.md#L163-L179) · 3 步 · 17.91 / 15.11 px）<br>
  保持四个查询头不变，KV 共享关系易懂。保留四列，常驻显示独立 KV 组数 4、2、1 和每种情况下的四个输出头。
- **图 08.03 · P1 重绘**　5.4 瓶颈总结（Mermaid · flowchart · [L444–480](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/01-standard-attention.md#L444-L480) · 16 / 7.62 px）<br>
  显存占用和访问次数最终都通向不可行，缺设备和规模条件。对照显式与分块前向，分列临时容量、传输量和计算量，把性能判断引到 Roofline。

<a id="p09"></a>

### 09　IO 感知与 GPU 内存层次结构

**修订稿**　[IO 感知与 GPU 内存层次结构](../../content/flashattention/01-theory/02-io-awareness.md) · 2 张时序图、1 张独立 SVG

原审查 P1 · 正文 · 推导原理

**降低中间矩阵读写为什么可能提高吞吐？**

- **现状**　[L84–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/02-io-awareness.md#L84-L100) 把 Roofline 画成决策树，[L156](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/02-io-awareness.md#L156)、[L271](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/02-io-awareness.md#L271) 两图计量范围又分别为完整前向和单个 Q 块。
- **改法**　固定 N、d、精度与设备，先算三步字节量，再比较同一范围的分块读写，最后看理论上界。
- **验收**　可复算显式三步 8Nd+8N² 字节并解释 156 FLOP/B 转折。　同读 [Flash Attention 核心理论](#p10)

- **图 09.01 · P2 修改**　1.1 四级内存层次（Mermaid · graph · [L16–34](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/02-io-awareness.md#L16-L34) · 16 / 13.6 px · 浅色、深色节点需查对比度）<br>
  容量、速度和存储层级放在长标签中，每个 SM 与整卡口径不突出。按片上与片外分区，给各层单列作用域、容量单位及本例放置的数据。
- **图 09.02 · P1 重绘**　2.2 Roofline 模型（Mermaid · graph · [L84–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/02-io-awareness.md#L84-L100) · 8.92 / 4.06 px · 浅色、深色节点需查对比度）<br>
  判断框看不到带宽与峰值算力两条上界怎样相交。以 FLOP/B、TFLOP/s 为轴，画 2.0×强度斜线和 312 平台，标转折点 156。
- **图 09.03 · P2 修改**　3.1 逐步内存访问分析 · 三次操作怎样读写中间矩阵（时序 SVG · [L156–184](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/02-io-awareness.md#L156-L184) · 6 步 · 17.92 / 13.88 px）<br>
  三次操作次序完整，但箭头未给矩阵大小，难回算总量。将 S、P 的四次读写各标 2N² 字节，Q、K、V、O 各标 2Nd。
- **图 09.04 · P1 修改**　4.3 IO 复杂度对比 · 固定一个 Q 行块时，谁读写 HBM（时序 SVG · [L271–291](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/02-io-awareness.md#L271-L291) · 4 步 · 17.92 / 13.88 px）<br>
  第二块只画装入就写回结果，终点叫输出却未回到 HBM。补 KV1 的消费与归一化，写回箭头指向 HBM，并注明其他 Q 块仍会读取 KV。

<a id="p10"></a>

### 10　Flash Attention 核心理论

**修订稿**　[Flash Attention 核心理论](../../content/flashattention/01-theory/03-flash-attention-theory.md) · 1 张 Mermaid、2 张状态图、1 张独立 SVG

原审查 P0 · 正文 · 推导原理

**按文中给定的片上容量，选出的 tile 真能放下吗？**

- **现状**　[L73–76](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/03-flash-attention-theory.md#L73-L76) 声称保证驻留。取 d=64、M=16384 个元素，两边均为 64，代回同文公式需 20480，超过预算。
- **改法**　区分渐近选块和实际约束，说明容量单位，给一个满足不等式的分块。同时核对 L402–408 的节省倍数。
- **验收**　以同一简化模型代入 32×64，需求为 14336 个元素，不据此推断真实内核占用。　同读 [分块策略与调度](#p13)

- **图 10.01 · P1 修改**　2.4 分块计算示意图 · 固定一个 Q 块，遍历 KV 块（独立 SVG · [L82](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/03-flash-attention-theory.md#L82) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/fa-tile-scan.svg) · 4 步 · 22.78 / 11.52 px）<br>
  扫完的格子一直留勾，读者不易知道消耗后保留了什么。矩阵旁常驻 m、ℓ、u，标出分数块可覆盖而行统计继续保留，最后显示 O。
- **图 10.02 · P1 重绘**　3.5 Online Softmax 增量更新流程图（Mermaid · graph · [L250–291](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/03-flash-attention-theory.md#L250-L291) · 1.99 / 0.9 px）<br>
  把相同长公式分别塞进第 1、2、j 块，图横向过长。只画一次递推，输入旧状态和新块，突出校正因子同时作用于 ℓ 与 u。
- **图 10.03 · P1 修改**　4.1 Flash Attention Forward Pass（文本示意 · [L301–352](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/03-flash-attention-theory.md#L301-L352)）<br>
  L342–343 每轮归一化与前文最后再除都能成立，但 O 所指不同，直接切换易混淆。统一用 u 表示未归一化累加量，末尾 O=u/ℓ，或另标两种等价写法。
- **图 10.04 · P1 重绘**　5.4 内存使用对比图（Mermaid · graph · [L415–453](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/03-flash-attention-theory.md#L415-L453) · 8.22 / 3.74 px）<br>
  按二进制单位算，512 MiB 除以 64 KiB 为 8192，和图中的 16384 倍不符。统一矩阵份数和精度，若计两张 FP16 矩阵则应为 1024 MiB，再与表格对齐。
- **图 10.05 · P2 合并**　7.1 循环顺序的调换（文本示意 · [L503–513](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/03-flash-attention-theory.md#L503-L513)）<br>
  左右双列文本与后面的循环状态板重复。把两种外层循环头移到对比图列名，保留驻留对象及每轮读写差异。
- **图 10.06 · P1 重绘**　7.6 v1 与 v2 架构对比 · 循环次序决定哪一块驻留（状态 SVG · [L572–592](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/01-theory/03-flash-attention-theory.md#L572-L592) · 4 步 · 17.91 / 15.11 px）<br>
  先看完 FA1 才看到 FA2，切帧后不易比较同一时刻。用并排两幅 2×2 块矩阵，分别固定 KV 和 Q，标部分输出回写及复用次数。

<a id="p11"></a>

## 11　核心算法

**修订稿**　[核心算法](../../content/flashattention/02-core-algorithm/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**通用算法在哪一步开始依赖 Hopper？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/_index.md#L9) 仅直链在线 softmax，后续分块、前向和反向没有对应边界。
- **改法**　用文字表列每篇要追踪的状态和实现版本，给出算法与 SM90 两条入口。
- **验收**　能先手算再选读具体硬件管线。　同读 [Online Softmax 算法详解](#p12)

<a id="p12"></a>

### 12　Online Softmax 算法详解

**修订稿**　[Online Softmax 算法详解](../../content/flashattention/02-core-algorithm/01-online-softmax.md) · 1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 手算与算法

**第二块出现更大分数时，旧统计量为什么同时减半？**

- **现状**　[L46–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/01-online-softmax.md#L46-L57) 例子完整，[L142–144](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/01-online-softmax.md#L142-L144) 却把单行扫描数直接写成 HBM 读取次数，易误解为整个内核总访问量。
- **改法**　以 2.375 的例子贯穿公式与 Hopper 调用，分开讲行扫描、分块重复读取和实测流量。
- **验收**　能推得校正因子 1/2、最终 ℓ=2、u=4.75，并与一次计算对齐。　同读 [标准 Attention 机制 - 理论基础](#p08)

- **图 12.01 · P2 保留**　一行注意力，两块数据 · 一行注意力分数，分两块读入（独立 SVG · [L57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/01-online-softmax.md#L57) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/fa-tiles.svg) · 4 步 · 23.79 / 12.04 px）<br>
  两块数据、校正因子和最终输出有可复算的完整数字。保留四帧，图旁给静态末值和一次归一化的 19/8，便于直接核对。
- **图 12.02 · P1 重绘**　2.4 三种方案对比（Mermaid · graph · [L120–145](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/01-online-softmax.md#L120-L145) · 4.44 / 2.02 px）<br>
  3N、2N、N 没说读取何物，单遍融合还额外包含 PV。比较同一行分数的遍历遍数，分列是否物化概率、是否融合 PV，勿当作整卡访存次数。
- **图 12.03 · P2 修改**　3.2 主循环中的调用顺序（Mermaid · sequenceDiagram · [L197–227](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/01-online-softmax.md#L197-L227) · 12.37 / 5.62 px）<br>
  同为 rescale_o 的两处调用目的不同，读者要回查公式。分别标历史校正 1/2 与末尾 1/ℓ，写明二者在循环内外的不同位置。

<a id="p13"></a>

### 13　分块策略与调度

**修订稿**　[分块策略与调度](../../content/flashattention/02-core-algorithm/02-tiling-strategy.md) · 1 张 Mermaid

原审查 P1 · 正文 · 手算与算法

**一个 Q 块要读几个 KV 块，又该分给多少任务？**

- **现状**　[L157–178](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/02-tiling-strategy.md#L157-L178) 的可见上界与 [L291](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/02-tiling-strategy.md#L291)、[L428](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/02-tiling-strategy.md#L428) 两种选择流程分离，调度器类别和 split 数容易混为一谈。
- **改法**　按块大小、可见范围、工作分配、是否拆分逐步推算，区分算法边界与具体版本的启发式。
- **验收**　在等长六行、块长 2 时得出三个 Q 块分别需要 1、2、3 个 KV 块。　同读 [因果遮蔽与 Masking](#p31)

- **图 13.01 · P2 修改**　1. 分块策略概述（Mermaid · graph · [L29–56](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/02-tiling-strategy.md#L29-L56) · 6.53 / 2.97 px）<br>
  形状、掩码、硬件和输出相互连线，输入对哪项选择有影响不明显。按几何分块、可见范围、调度三列展开，给每列一个实际输出。
- **图 13.02 · P1 重绘**　3.1 核心思想 · 因果分块的上界随 Q 位置移动（状态 SVG · [L157–173](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/02-tiling-strategy.md#L157-L173) · 3 步 · 17.91 / 15.11 px）<br>
  单列文字描述三类块，切到下一帧就看不到上界如何移动。画 3×3 块矩阵逐行高亮，对角块细分可见格，右边标排他上界。
- **图 13.03 · P1 修改**　4.1 调度器概览（Mermaid · graph · [L291–303](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/02-tiling-strategy.md#L291-L303) · 12.07 / 5.49 px）<br>
  起点分别进入持久化和反向判断，可能同时得到两个终点。先区分前向与反向，再按所选源码版本核对调度器分支和适用条件。
- **图 13.04 · P1 修改**　5.2 num_splits_heuristic() 决策逻辑（Mermaid · graph · [L428–442](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/02-tiling-strategy.md#L428-L442) · 12.99 / 5.91 px）<br>
  决策把 50 MB 写为无条件阈值，效率选择缺算例。标设备和源码版本，用三个 split 候选展示波次效率及达到阈值的最小值。

<a id="p14"></a>

### 14　前向传播算法详解

**修订稿**　[前向传播算法详解](../../content/flashattention/02-core-algorithm/03-forward-pass.md) · 1 张 Mermaid、1 张时序图、1 张状态图、1 张时间轴

原审查 P1 · 正文 · 手算与算法

**搬运组什么时候能安全覆盖前一块数据？**

- **现状**　[L107](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L107)、[L353](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L353)、[L376](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L376) 和 [L441](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L441) 分散表示交接与重叠，缺同一对缓冲区从写入到复用的连续记录。
- **改法**　固定一个 Q 块、三对 KV 和两个 stage，按先装入、并发推进、排空写回组织，源码细节接前向内核篇。
- **验收**　能指出 KV2 写回 stage 0 之前必须等哪次 release。　同读 [前向内核实现解析](#p19)

- **图 14.01 · P2 修改**　1.2 线程组织（文本示意 · [L41–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L41-L47)）<br>
  线程树只列组名，难分线程数量与当前角色。保留示例线程数，附上每组读写的缓冲和等待的信号，注明所选配置。
- **图 14.02 · P1 修改**　2.1 核心思想 · Hopper 前向的交接顺序（时序 SVG · [L107–131](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L107-L131) · 5 步 · 17.92 / 13.88 px）<br>
  只展示第一块交接，然后直接写回最终结果。显式圈出每对 KV 重复的装入、等待、计算和释放，循环外才写 O 与 LSE。
- **图 14.03 · P2 重绘**　3.3 TMA 异步加载（文本示意 · [L197–203](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L197-L203)）<br>
  两行箭头把异步发射与拷贝完成压成一个动作。并排画发起线程、搬运和等待方，区分发射、可执行其他工作和收到完成信号。
- **图 14.04 · P1 重绘**　5.1 流水线的目的（文本示意 · [L325–329](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L325-L329)）<br>
  方括号中英文宽度不同，第二阶段的加载与计算不易比较。用两条共轴泳道标 producer 和 consumer，K0 就绪才可算，在其下对齐 K1 加载，末端补最后一次消费。
- **图 14.05 · P2 修改**　5.2 流水线阶段数（文本示意 · [L340–344](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L340-L344)）<br>
  三个形状写成独立声明，多阶段占用与单份 Q 的区别不突出。画两列 K、V 缓冲配一份共享 Q，注明 kStages 取 2 时的容量因子，连接到下方同步事件。
- **图 14.06 · P1 合并**　5.3 Barrier 同步机制（文本示意 · [L353–356](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L353-L356)）<br>
  两个 stage 的字符链完全相同，看不出交错关系。并入双缓冲泳道，注明 stage 0 的首次和再次使用之间必须有 release。
- **图 14.07 · P2 合并**　6.1 标准执行顺序的瓶颈（文本示意 · [L366–368](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L366-L368)）<br>
  串行基准与下一段重叠图分离，时间范围无法对照。将连续两轮 QK、softmax、PV 作为下一张图的基准行。
- **图 14.08 · P1 重绘**　6.2 IntraWGOverlap 的优化（文本示意 · [L376–380](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L376-L380)）<br>
  靠空格与一个双向符号表示重叠，缺少等待和结果依赖。按逻辑时间画 j 与 j+1 两轮发射和完成位置，注明示意长度不代表实测耗时。
- **图 14.09 · P1 修改**　8.1 单个 Tile 的执行流程（Mermaid · graph · [L441–479](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L441-L479) · 11.9 / 5.41 px）<br>
  跨组信号和组内工作同为流程边，难区分等待与普通顺序。两列对齐生产、消费，用不同线型标就绪和释放，沿边写 stage 编号。
- **图 14.10 · P2 重绘**　8.2 多 Tile 的持久化执行（文本示意 · [L485–499](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/03-forward-pass.md#L485-L499)）<br>
  字符框逐个重复 tile，无法看出哪些状态在下一轮保留。画一个持续存在的线程块依次领取两个工作编号，突出更新 Q 和重置行统计。

<a id="p15"></a>

### 15　反向传播算法详解

**修订稿**　[反向传播算法详解](../../content/flashattention/02-core-algorithm/04-backward-pass.md) · 1 张 Mermaid、1 张时序图、2 张状态图

原审查 P1 · 正文 · 手算与算法

**反向没有保存整张 P，如何恢复概率并分摊三种梯度？**

- **现状**　[L156–201](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L156-L201) 公式图与 [L254](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L254) 固定 KV 的累加分离，[L458](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L458) 又把数据当作消息角色，读者难追踪同一块。
- **改法**　先跟一个分数用 LSE 复原概率，再固定 KV0 展开两个 Q 块的贡献，dQ 专设跨块归并说明。
- **验收**　能解释 dK、dV 就地累加与 dQ 跨任务汇总的区别。　同读 [反向内核实现解析](#p20)

- **图 15.01 · P2 修改**　1.2 重计算策略（文本示意 · [L50–59](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L50-L59)）<br>
  两段文字只写复杂度，保存和重算的成本单位不同。用表列保存的对象、元素数和额外计算，明确基础前后向共同成本不在比较内。
- **图 15.02 · P1 重绘**　2.2 计算流程总结（Mermaid · graph · [L156–201](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L156-L201) · 7.5 / 3.41 px）<br>
  大量中间量和三份梯度同时展开，重建 P 的用途不突出。从缩放分数与 LSE 合成 P，再分叉计算 dV 与经 dS 的 dQ、dK。
- **图 15.03 · P2 保留**　3.1 前向 vs 反向的循环顺序（文本示意 · [L225–238](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L225-L238)）<br>
  并列循环能看出外层换向，窄屏下两列难对齐。用表格保留外循环、累加器、内循环、写回四对行，标出哪个块固定不动以及 dQ 在何处汇合。
- **图 15.04 · P1 修改**　3.2 为什么反向选择 N-outer · 固定一个 KV 块时怎样累计梯度（状态 SVG · [L254–274](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L254-L274) · 4 步 · 17.91 / 15.11 px）<br>
  贡献 0、贡献 0+1 容易被当成数值，dQ 只见于末帧说明。用 Q₀、Q₁ 下标标贡献来源，分行展示累计 dK、dV 与外送的 dQ。
- **图 15.05 · P2 合并**　4.2 线程组织 — 双 Warp Producer（文本示意 · [L344–351](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L344-L351)）<br>
  双 warp 线程树和实现篇的分工图重复。保留加载与回写角色说明，详细 warp 编号和屏障转到内核图。
- **图 15.06 · P1 重绘**　5.2 bwd_step — 单个 Q-block 的梯度计算 · 反向时重建一个概率块（时序 SVG · [L458–482](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L458-L482) · 5 步 · 17.92 / 13.88 px）<br>
  Q 和 K、行统计等都是数据，用消息箭头会混淆运算关系。改成单行数值依赖图，把 P=exp(S−LSE) 接到 dV、dP 与 dS 分支。
- **图 15.07 · P1 重绘**　6.3 策略 2: TMA 写回（文本示意 · [L675–685](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L675-L685)）<br>
  最后 dQEmpty 箭头没有回到等待写入的消费方。用双泳道闭合 Empty、写共享内存、Full、搬出、再 Empty 的握手，标缓冲编号。
- **图 15.08 · P2 重绘**　7.1 结构对比（Mermaid · graph · [L719–742](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L719-L742) · 16 / 13.6 px）<br>
  两组节点只是依次串接，无法逐项比较外层循环及写回差异。改双列表，同行对齐固定对象、扫描方向、累加结果和归并方式。
- **图 15.09 · P2 保留**　8.5 Epilogue — dK/dV 的写回（文本示意 · [L844–852](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/02-core-algorithm/04-backward-pass.md#L844-L852)）<br>
  寄存器到共享内存再到全局的短链适合文字。保留方向，在转换处注明输入、输出精度，并与 dQ 的独立写回路线区分。

<a id="p16"></a>

## 16　CUDA 内核解析

**修订稿**　[CUDA 内核解析](../../content/flashattention/03-cuda-kernel/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**读 SM80 与 SM90 源码之前要先掌握哪些硬件概念？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/_index.md#L9) 提到两个不同代码目录，缺少条件对应的首个阅读入口。
- **改法**　按先懂线程和内存、再读前向、最后追反向列出目录与链接，表格足够。
- **验收**　能区分硬件代际和源码目录两个维度。　同读 [GPU 编程基础与 Hopper 架构](#p17)

<a id="p17"></a>

### 17　GPU 编程基础与 Hopper 架构

**修订稿**　[GPU 编程基础与 Hopper 架构](../../content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md) · 3 张 Mermaid、1 张时序图、1 张时间轴

原审查 P0 · 正文 · 内核进阶

**为什么读 K0 时能同时装入 K1？**

- **现状**　[L475–478](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L475-L478) 把 stage 0 的释放连向 stage 1 写入，与 [L483–484](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L483-L484) 的并发示意冲突。[L213](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L213) 还在 HBM 后另画片外 DRAM。
- **改法**　按硬件层次、一次搬运、双缓冲重排。算术强度与 IO 篇统一读写口径，CuTe 细节按需展开。
- **验收**　读取 K0 与搬入 K1 可重叠，释放 0 后才能在那里写 K2。　同读 [前向传播算法详解](#p14)

- **图 17.01 · P2 修改**　1.2 GPU 硬件层次（Mermaid · graph · [L36–58](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L36-L58) · 11.73 / 5.33 px）<br>
  多层 GPC、TPC 重复嵌套，但分数块实际在哪里算不明显。只放大一个 SM，旁边标整卡共享 L2、HBM 和本例的线程块所在处。
- **图 17.02 · P2 修改**　1.3 SM 内部结构（Mermaid · graph · [L79–108](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L79-L108) · 4.03 / 1.83 px）<br>
  执行单元和存储资源并列，缺一条能跟踪的数据路径。用一次 K 块传输标 TMA、共享内存与矩阵乘的关系，说明哪些资源按 SM 计。
- **图 17.03 · P2 修改**　2.1 Grid → Block → Thread 层次（Mermaid · graph · [L130–146](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L130-L146) · 11.62 / 5.29 px）<br>
  网格框套线程框，缺少块坐标到算法工作项的对应。明确选一个简化 grid，给 block 编号映射到 batch、head 和 Q 行区间。
- **图 17.04 · P2 重绘**　2.3 持久化内核（Persistent Kernel）（文本示意 · [L177–189](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L177-L189)）<br>
  字符链比较不同数量的 block，读者难判断是否完成同样工作。固定四个 tile，左右对照四块各做一次与两块各领取两项，标出退出时点。
- **图 17.05 · P1 重绘**　3.1 内存层次详解（Mermaid · graph · [L202–215](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L202-L215) · 6.22 / 2.83 px）<br>
  把 HBM 后面又画一层片外 DRAM，和下方 HBM3 表格冲突。终点统一为片外 HBM，分开列容量、带宽和作用域，不把层级间箭头当实测链路。
- **图 17.06 · P1 修改**　3.2 Arithmetic Intensity（算术强度）（文本示意 · [L242–252](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L242-L252)）<br>
  把两张矩阵容量当作全部读写，分块路径又默认 KV 只读一次。按 IO 篇统计 S、P 各读写一次共 128 MiB，另列 Q 块数与 KV 重读假设。
- **图 17.07 · P2 重绘**　3.3 Bank Conflict（文本示意 · [L260–274](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L260-L274)）<br>
  只列头尾线程并断言周期数，难看出 bank 编号为何回绕。画同一 warp 的 lane 与 bank 编号配对，高亮步长 2 时 0、16 到不同地址同一 bank。
- **图 17.08 · P2 删除**　4.3 TiledMma 与 TiledCopy（文本示意 · [L326–336](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L326-L336)）<br>
  两组项目符号作为代码块显示，无法直观看出 MMA 和拷贝的区别。改成职责、输入布局和输出布局的简表。
- **图 17.09 · P2 修改**　5.1 TMA — Tensor Memory Accelerator · TMA 拷贝与消费者何时碰到同一块（时序 SVG · [L348–368](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L348-L368) · 4 步 · 17.92 / 13.88 px）<br>
  搬运时序已有等待点，缺少具体缓冲号。沿用 K0 和 stage 0，明确发起、完成和允许消费者读取的三个时刻。
- **图 17.10 · P2 修改**　5.3 Warp Specialization（Mermaid · graph · [L425–444](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L425-L444) · 11.57 / 5.26 px）<br>
  生产和计算组之间只有泛称的 Pipeline Barrier。分别标数据可读和缓冲可写的双向信号，让箭头对应一次实际交接。
- **图 17.11 · P0 重绘**　5.4 异步 Pipeline（Mermaid · graph · [L462–479](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L462-L479) · 16 / 12.87 px）<br>
  释放 stage 0 后才指向写 stage 1，错误表达了两槽之间的依赖。两条独立泳道横向推进，release 回到同一槽，K1 可以在读 K0 时搬入。
- **图 17.12 · P1 合并**　5.4 异步 Pipeline（文本示意 · [L481–485](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L481-L485)）<br>
  现有字符时间表比上图准确，两份示意却互相矛盾。以 K0 到 K3 的交错次序为准并入双缓冲图，保留文字说明作静态摘要。
- **图 17.13 · P2 修改**　6.1 特性组合全景（Mermaid · graph · [L506–538](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L506-L538) · 5.04 / 2.29 px）<br>
  硬件特性一起铺开，加载、计算和同步之间缺统一对象。高亮 K0 从搬运到 QK 的路径，再用另一种线型表示 K1 的预取。
- **图 17.14 · P2 重绘**　6.5 Cluster — SM 间协作（文本示意 · [L580–585](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/01-gpu-programming-basics.md#L580-L585)）<br>
  字符箭头把 SM 和 block 并成同一种角色，未显式标共享区域归属。画两个 block 各自的共享区，标一条跨块访问边和需要的同步边界。

<a id="p18"></a>

### 18　SM90 内核架构解析

**修订稿**　[SM90 内核架构解析](../../content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md) · 1 张 Mermaid、2 张时序图、2 张状态图

原审查 P1 · 正文 · 内核进阶

**同一段共享内存何时能从 V 改存 O？**

- **现状**　[L127–143](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md#L127-L143) 只列占用者，[L305](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md#L305) 的双缓冲与 [L490](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md#L490) 的 Q 屏障又使用不同对象，读者容易混淆复用约束。
- **改法**　先画 V 与 O 的地址重叠，再分别讲 K 缓冲轮换和 Q 覆盖条件，最后映射到具体同步原语。
- **验收**　能说明 V 最后一次读取、同步完成与写入 O 的先后。　同读 [SM80 内核实现对比](#p21)

- **图 18.01 · P1 重绘**　2.2 smem_o 与 smem_v 的对齐 · 同一片共享内存在两个阶段改作何用（状态 SVG · [L127–143](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md#L127-L143) · 3 步 · 17.91 / 15.11 px）<br>
  标题强调地址重用，实际是三个阶段的文字替换。固定同一条地址轴，依次标 V 有效、等待完成、O 写入，突出两者不能同时占用。
- **图 18.02 · P2 保留**　4.3 Pipeline 操作流程 · 双缓冲 stage 怎样交替复用（状态 SVG · [L305–321](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md#L305-L321) · 3 步 · 17.91 / 15.11 px）<br>
  K0、K1、K2 已清楚表现双缓冲交替。保留三帧，补清晰的槽号和 stage 0 可再次写入的条件，供 GPU 基础篇引用。
- **图 18.03 · P2 修改**　6.3 变体组合爆炸（Mermaid · graph · [L448–469](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md#L448-L469) · 5.1 / 2.32 px）<br>
  运行时条件分支众多，未示范一组参数最后落到哪个模板。固定一个 SM90 前向例子，逐层高亮设备、精度、头维和选中的变体。
- **图 18.04 · P1 重绘**　7.1 前向内核的命名屏障（文本示意 · [L490–499](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md#L490-L499)）<br>
  两轮字符说明掩盖 QueryEmpty 是下次覆盖前的许可。画生产、消费两列，让 barrier_Q 向右交付，QueryEmpty 向左返回后再加载 Q1。
- **图 18.05 · P2 修改**　8.2 Producer-Consumer 分支 · 一个 Hopper tile 在内核中遇到哪些角色（时序 SVG · [L576–596](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/02-kernel-architecture-sm90.md#L576-L596) · 4 步 · 17.92 / 13.88 px）<br>
  取到工作项后只经历一轮 KV 交接，易误把一个 KV 块当完整任务。将 Q 行块和 head 写进工作项，在 KV 交接外画重复区，末尾写 O。

<a id="p19"></a>

### 19　前向内核实现解析

**修订稿**　[前向内核实现解析](../../content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md) · 1 张 Mermaid、1 张时序图、1 张状态图、1 张时间轴

原审查 P1 · 正文 · 内核进阶

**前一轮 PV 与下一轮 QK 在哪里真正重叠？**

- **现状**　[L317–334](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L317-L334) 用两条串行箭头比较重叠，[L144](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L144)、[L409](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L409) 用两套编号描述 K、V，读者不能对应同一轮。
- **改法**　固定块号和 stage 编号，先讲无重叠，再把发射、计算、等待、释放映射到 fwd_step，FP8 独立说明。
- **验收**　能指出同一轮读取哪两个缓冲以及何时允许重标定 O。　同读 [前向传播算法详解](#p14)

- **图 19.01 · P1 修改**　1.4 内层循环与 Pipeline 推进（文本示意 · [L144–151](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L144-L151)）<br>
  时间编号像测量数据，且只列 load，没有槽位何时可重写。改为逻辑轮次表，沿 K、V 两列加槽号和释放条件，注明 V 滞后一轮的适用配置。
- **图 19.02 · P2 重绘**　2.4 MmaPV_is_RS 优化（文本示意 · [L298–305](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L298-L305)）<br>
  reg 到 smem 的字符链看不出跳过哪一次落地。以同一份 P 为起点并排画寄存器直传和共享内存中转，圈出省去的写、读和同步。
- **图 19.03 · P1 重绘**　3.1 重叠策略（Mermaid · graph · [L317–334](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L317-L334) · 6.5 / 2.96 px）<br>
  两条流程均是首尾相接的节点，看不见异步运行区间。用共轴泳道分别标发射、在途和等待，突出 PV_j 与 QK 下一轮的交叠，标明非实测。
- **图 19.04 · P1 合并**　3.4 Pipeline 阶段的交错（文本示意 · [L409–417](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L409-L417)）<br>
  s−1 与前面 n−1、n−2 两套编号缺对照。并入管线表，为每轮补当前 QK 和滞后一轮的 PV 输入，标出槽号回绕。
- **图 19.05 · P2 修改**　5.1 Epilogue 的两阶段流程 · 一个 O tile 的写回路径（时序 SVG · [L504–520](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L504-L520) · 3 步 · 17.92 / 13.88 px）<br>
  写回路线说明了位置，未展示片段重排。用一个 2×2 小块标线程持有的元素及最终行列位置，注明转换前后精度。
- **图 19.06 · P2 重绘**　6.1 V 转置（Transpose_V）（文本示意 · [L649–655](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L649-L655)）<br>
  四行指令没有展示被转置的维度，难区分逻辑转置与内存布局。给一个带位置编号的小 V 块，前后标 smem_vt、寄存器与 smem_v 的索引映射。
- **图 19.07 · P2 修改**　7.2 数据流总览（Mermaid · graph · [L718–761](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/03-forward-kernel-impl.md#L718-L761) · 7.99 / 3.63 px）<br>
  HBM、共享内存与寄存器连线交叉，O 和 LSE 的写回难追。按存储层分带，分别突出 QK、PV 与两种输出，局部优化以链接代替重复边。

<a id="p20"></a>

### 20　反向内核实现解析

**修订稿**　[反向内核实现解析](../../content/flashattention/03-cuda-kernel/04-backward-kernel-impl.md) · 1 张时序图

原审查 P1 · 正文 · 内核进阶

**五次矩阵乘中哪些生成中间量，哪些累加输入梯度？**

- **现状**　[L227–247](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/04-backward-kernel-impl.md#L227-L247) 图名叫五次，只有四步，还把 dQ 和 dK 合在同一步。
- **改法**　给每次乘法独立编号，分开非矩阵的行修正，再讲加载 warp 与回写 warp 怎样协作。
- **验收**　能从 dS 分别写出 dQ、dK 的输入、转置和缩放。　同读 [反向传播算法详解](#p15)

- **图 20.01 · P1 修改**　1.2 为什么需要两个 Warp（Mermaid · graph · [L49–77](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/04-backward-kernel-impl.md#L49-L77) · 3.25 / 1.48 px）<br>
  加载与回写两条支路同时出现，多条屏障边难辨究竟保护哪块数据。按缓冲类型分组，用 Full 和 Empty 方向区分生产完成与允许覆盖。
- **图 20.02 · P2 重绘**　2.2 Barrier_KV 同步（文本示意 · [L131–141](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/04-backward-kernel-impl.md#L131-L141)）<br>
  字符顺序无法显示预期字节计数与 K、V 两次完成的关系。画屏障计数条，标 K 与 V 各占的字节数，计数满足后才能消费。
- **图 20.03 · P1 重绘**　4.1 五次 GEMM 的执行顺序 · 五次矩阵乘分别产生哪种梯度（时序 SVG · [L227–247](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/04-backward-kernel-impl.md#L227-L247) · 4 步 · 17.92 / 13.88 px）<br>
  五个乘法被压为四条消息，且标题暗示每个乘法都直接生成梯度。分列 S、dV、dP、dQ、dK 五行，另标 LSE 重建 P 与行修正生成 dS。
- **图 20.04 · P2 修改**　7.2 Mma_dKV_is_RS — 寄存器直传（文本示意 · [L549–557](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/04-backward-kernel-impl.md#L549-L557)）<br>
  标准和直传路线为两条长文本，寄存器与共享内存边界不清。按 P 的位置排列两路，强调免去中转的操作及已满足的布局条件。

<a id="p21"></a>

### 21　SM80 内核实现对比

**修订稿**　[SM80 内核实现对比](../../content/flashattention/03-cuda-kernel/05-kernel-sm80.md) · 正文与表格

原审查 P1 · 正文 · 内核进阶

**同样加载一个 K 块，SM80 与 SM90 谁发起、谁等待？**

- **现状**　[L57–103](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/05-kernel-sm80.md#L57-L103) 连续三次解释搬运，[L345–361](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/05-kernel-sm80.md#L345-L361) 标题为性能对比，实际只有实验计划。
- **改法**　按相同输入和操作列两代实现，明确目录与配置，测量方法和实际结果分开，未测不写胜负。
- **验收**　可分别指出发起者、完成通知和计算方，能给出公平计时条件。　同读 [SM90 内核架构解析](#p18)

- **图 21.01 · P2 合并**　2.1 SM80 的 cp.async 加载（文本示意 · [L57–68](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/05-kernel-sm80.md#L57-L68)）<br>
  逐线程拷贝说明与下方时序重叠。把同一块的线程分段、发射与等待事件放入 SM80 一列。
- **图 21.02 · P2 合并**　2.2 SM90 的 TMA 加载（文本示意 · [L72–79](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/05-kernel-sm80.md#L72-L79)）<br>
  TMA 独立列成文本，切换段落后不易比较。与前一图同轴对照，标出发起线程和异步完成通知。
- **图 21.03 · P1 重绘**　2.3 关键差异 · 一块输入怎样从全局内存到矩阵乘（时序 SVG · [L83–103](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/05-kernel-sm80.md#L83-L103) · 4 步 · 17.92 / 13.88 px）<br>
  两种实现是对照关系，线性播放容易被看成同一条运行路径。双列比较从 HBM 到共享内存再到矩阵乘的发起、等待、消费过程。
- **图 21.04 · P2 合并**　3.1 SM80 的统一线程模型（文本示意 · [L122–129](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/05-kernel-sm80.md#L122-L129)）<br>
  列举多条相同 warp 职责，重复信息占据页面。与 SM90 并列，按加载、计算、回写三个责任标每组是否参与。
- **图 21.05 · P2 重绘**　3.2 SM90 的 Warp Specialization（文本示意 · [L154–160](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/05-kernel-sm80.md#L154-L160)）<br>
  固定线程组树没有标明是哪一个内核配置。注明示例的实际变体，使用和 SM80 一致的职责矩阵，高亮生产和消费分工。
- **图 21.06 · P1 删除**　7.1 端到端性能对比 · 同一个形状怎样比较两代实现（状态 SVG · [L345–361](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/03-cuda-kernel/05-kernel-sm80.md#L345-L361) · 3 步 · 17.91 / 15.11 px）<br>
  单列轮换的实验步骤没有任何测量值，不能充当性能比较。换成验证清单及两列报告模板，分别记录硬件、内核、误差和热态时间。

<a id="p22"></a>

## 22　Python API

**修订稿**　[Python API](../../content/flashattention/04-python-api/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**已有 Q、K、V 时如何找到符合当前布局的接口？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/_index.md#L9) 概括四类输入，缺从调用场景直达签名与调用样例的路径。
- **改法**　用小表按等长、打包、变长和追加 KV 链接签名与示例，表中标适用代际，无需图。
- **验收**　给一组形状即可选中对应接口。　同读 [Flash Attention 快速上手指南](#p06)

<a id="p23"></a>

### 23　Python API 参考

**修订稿**　[Python API 参考](../../content/flashattention/04-python-api/01-api-reference.md) · 1 张状态图

原审查 P1 · 正文 · 调用算子

**Q 头多于 KV 头时能使用哪一种打包接口？**

- **现状**　[L34–35](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/01-api-reference.md#L34-L35) 称所有函数都支持更少的 KV 头，[L157](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/01-api-reference.md#L157) 的 QKV packed 只有一个 H。[L319–327](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/01-api-reference.md#L319-L327) 的缓存若已有有效长度，则缺少对应数据初始化。
- **改法**　按接口列头数关系，补布局轴图，分页示例写清已填数据和实际长度。
- **验收**　Hq=4、Hkv=2 时能说明为何不能直接堆成 [B,S,3,H,D]，并选出有效布局。　同读 [基础用法](#p36)

- **图 23.01 · P2 保留**　4.1 核心概念（文本示意 · [L208–217](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/01-api-reference.md#L208-L217)）<br>
  长度 3 和 5 能直接推到偏移 0、3、8，但两行复用 tok0 使来源难辨。给两序列前缀 A、B，去掉两个 PAD 后保留原颜色与位置，在边界标 cu_seqlens 三个值。

<a id="p24"></a>

### 24　Autograd 集成与编译支持

**修订稿**　[Autograd 集成与编译支持](../../content/flashattention/04-python-api/02-autograd-integration.md) · 1 张 Mermaid

原审查 P1 · 正文 · 调用算子

**反向需要保存哪些数据，怎样避免保存整张概率矩阵？**

- **现状**　[L224–244](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/02-autograd-integration.md#L224-L244) 小节名为内存对比，实际只有传递顺序。[L424](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/02-autograd-integration.md#L424) 又把 fake 追踪与运行时路径分画，难查哪一步分配。
- **改法**　用一个稠密输入按对象列形状、精度、是否已有存储及存活期，再讲编译路径。
- **验收**　能指出 LSE 的作用，区分保存引用和新增显存占用。　同读 [反向调用链追踪](#p28)

- **图 24.01 · P2 重绘**　2.1 六个 Function 类（Mermaid · graph · [L49–95](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/02-autograd-integration.md#L49-L95) · 5.37 / 2.44 px）<br>
  六个近似名字的 Function 与入口交叉连线，查单个变体很慢。按等长和变长分行、三种打包方式分列，每格给公开函数及对应 Function。
- **图 24.02 · P1 修改**　3.3 前向与反向的内存占用对比 · 前向保存什么，反向何时再读（时序 SVG · [L224–244](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/02-autograd-integration.md#L224-L244) · 4 步 · 17.92 / 13.88 px）<br>
  标题承诺内存对比，箭头只写保存中间量。沿前向到反向画驻留区间，逐行列 QKV、O、LSE、RNG，旁注没有完整 P 的原因。
- **图 24.03 · P1 修改**　5.5 完整调用链（Mermaid · graph · [L424–441](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/02-autograd-integration.md#L424-L441) · 3.34 / 1.52 px）<br>
  两路停在不同抽象层，难以判断 fake 调用是否真的做了注意力。区分追踪期形状推导与运行期计算，按同一版本将两条实际调用汇到共同扩展。

<a id="p25"></a>

### 25　模块与层

**修订稿**　[模块与层](../../content/flashattention/04-python-api/03-modules-and-layers.md) · 3 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 调用算子

**为什么前置归一化的 Block 要同时返回隐藏状态和残差？**

- **现状**　[L424–431](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/03-modules-and-layers.md#L424-L431) 两条平铺顺序省略残差外部来源，[L467–484](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/03-modules-and-layers.md#L467-L484) 又将双输出压到同一节点。
- **改法**　先讲同一层输入的投影与拆头，再跨两层追踪残差何时相加，最后比较并行分支。
- **验收**　能指出第二层接收的一对张量从哪里来，最终如何合并。　同读 [KV Cache 与推理优化](#p32)

- **图 25.01 · P2 修改**　1. 概述（Mermaid · graph · [L22–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/03-modules-and-layers.md#L22-L46) · 8.52 / 3.87 px）<br>
  自底向上的组件栈易被当成运行时调用方向。标明封装关系，另用高亮边从 Block 下行到一个实际调用入口。
- **图 25.02 · P2 修改**　3.3 前向传播路径 · 一批隐藏状态如何经过自注意力层（时序 SVG · [L197–217](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/03-modules-and-layers.md#L197-L217) · 4 步 · 17.92 / 13.88 px）<br>
  投影和合头后的形状只有在图注里。将 [B,S,D]、[B,S,3,H,d] 与 [B,S,H,d] 放到边上，常驻 H×d=D。
- **图 25.03 · P2 合并**　5.2 Pre-Norm 结构（文本示意 · [L424–426](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/03-modules-and-layers.md#L424-L426)）<br>
  线性次序没有画 Add 的第二个输入。作为规范顺序的一行并入残差对照图，给每个 Add 补直通边。
- **图 25.04 · P1 合并**　5.2 Pre-Norm 结构（文本示意 · [L429–431](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/03-modules-and-layers.md#L429-L431)）<br>
  重排以 Dropout 开始，看不到它处理的是上层哪份结果。给出前层输出和下一层首步，在跨层边界标清何处承接残差。
- **图 25.05 · P1 重绘**　5.3 前向传播流程（Mermaid · graph · [L467–484](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/03-modules-and-layers.md#L467-L484) · 3.41 / 1.55 px）<br>
  Pre-Norm 与 Post-Norm 都只有主干，无法解释返回对象数量。上下两路分别显示隐藏状态和残差，在相加处汇合，标注层末返回值。
- **图 25.06 · P2 修改**　6.2 ParallelBlock（Mermaid · graph · [L560–578](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/04-python-api/03-modules-and-layers.md#L560-L578) · 16 / 14.9 px）<br>
  并行与串行模块路径没有把数据依赖和实际并发区分开。以同一输入连接两个可独立计算的分支，再汇合，注明这是依赖图。

<a id="p26"></a>

## 26　代码链路追踪

**修订稿**　[代码链路追踪](../../content/flashattention/05-code-walkthrough/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**数值不一致时先追源码还是先检查输入？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/_index.md#L9) 只概括前向、反向和排查顺序，缺从错误现象到具体章节的链接。
- **改法**　按前向结果、反向梯度、性能分三行文字入口，附最小复现要保留的形状和版本，无需图。
- **验收**　给定只在反向出现的误差，能定位梯度走读入口。　同读 [Flash Attention 代码库架构全景](#p05)

<a id="p27"></a>

### 27　前向调用链追踪

**修订稿**　[前向调用链追踪](../../content/flashattention/05-code-walkthrough/01-forward-call-trace.md) · 1 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 调试内核

**同一组 QKV 从 Python 到 CUDA 穿过了哪些接口？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/01-forward-call-trace.md#L6) 给 [2,1024,32,128]，[L8–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/01-forward-call-trace.md#L8-L16) 只列函数名，[L195](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/01-forward-call-trace.md#L195) 后的 FA3 时序又与前文 FA2 主线层次不同。
- **改法**　固定示例，逐层记录形状、causal 和头维的去向。FA3、FA4 作为按导入选择的平行入口。
- **验收**　可从一个 FA2 函数追到扩展及分发条件，不会把 Hopper 段当下一步。　同读 [前向内核实现解析](#p19)

- **图 27.01 · P1 修改**　开篇 · 前向调用链追踪（Mermaid · flowchart · [L8–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/01-forward-call-trace.md#L8-L16) · 6.27 / 2.85 px）<br>
  七个函数等距相连，分不清 Python 包装、扩展和设备边界。按三层分区，将 head_dim=128、causal=True 和参数结构标在跨层边。
- **图 27.02 · P2 修改**　FA3 的 Hopper 时序 · 调度器和 warp group 交接一个 tile（时序 SVG · [L203–223](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/01-forward-call-trace.md#L203-L223) · 4 步 · 17.92 / 13.88 px）<br>
  正文讲可重叠的流水，图只见单个 KV 的交接。图题标 FA3 示例和工作项范围，补第二次读取及复用信号，重叠时间另链内核篇。

<a id="p28"></a>

### 28　反向调用链追踪

**修订稿**　[反向调用链追踪](../../content/flashattention/05-code-walkthrough/02-backward-call-trace.md) · 1 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 调试内核

**反向调用返回的 dQ、dK、dV 为什么能恢复原始形状？**

- **现状**　[L12–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/02-backward-call-trace.md#L12-L36) 把去 padding 归给缓冲区，[L265–302](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/02-backward-call-trace.md#L265-L302) 的 dS 引入 D 却没有画出 D 的来源。
- **改法**　按包装层分配、内核累加、GQA 归并、裁掉补齐维度串起，单列 FA3 算法图与 FA2 边界。
- **验收**　能按输入形状核对三份梯度，并从 O 和 dO 得到行修正。　同读 [反向内核实现解析](#p20)

- **图 28.01 · P1 修改**　从一个头的一行看梯度 · 一次反向怎样填满三份梯度（时序 SVG · [L12–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/02-backward-call-trace.md#L12-L36) · 5 步 · 17.92 / 13.88 px）<br>
  最后一条消息从缓冲直接发向 Autograd，省去了真正做裁剪的包装层。让扩展返回 FA2 包装，标出恢复原始头维后再交给 Autograd。
- **图 28.02 · P1 重绘**　bwd_step 的 5 个 GEMM（Mermaid · graph · [L265–302](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/02-backward-call-trace.md#L265-L302) · 7.94 / 3.61 px）<br>
  dS 节点依赖 D，输入区没有 O 和逐行内积，无法由图复算。增加 O、dO 到 D 的归约支路，补 P 的指数恢复与 dQ、dK 缩放系数。

<a id="p29"></a>

### 29　调试指南

**修订稿**　[调试指南](../../content/flashattention/05-code-walkthrough/03-debug-guide.md) · 正文与表格

原审查 P1 · 正文 · 调试内核

**只有不等长输入出错时，怎样快速判断是否为 mask 对齐问题？**

- **现状**　[L22–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/03-debug-guide.md#L22-L47) 将错误类型直接连工具名，[L55](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/03-debug-guide.md#L55) 给错误字符串，却没将最小判据和下一步串起来。
- **改法**　以 2×5 因果样例先核对显式掩码和精度，再依据现象分流到扩展、显存、性能工具。
- **验收**　能在不启动 profiler 前定位参考实现与实际可见范围是否相同。　同读 [Python API 参考](#p23)

- **图 29.01 · P1 重绘**　1. 概述（Mermaid · graph · [L22–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/05-code-walkthrough/03-debug-guide.md#L22-L47) · 7.24 / 3.29 px）<br>
  输入错误和精度问题都指向参考对比，OOM 直接指向内存检查工具。按报错阶段分支，先查布局和有效范围，再看峰值分配、越界或延迟，标预期信号。

<a id="p30"></a>

## 30　高级特性

**修订稿**　[高级特性](../../content/flashattention/06-advanced-features/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**处理一个新 token 时，mask、头映射和页表分别回答什么？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/_index.md#L9) 对三个机制已有区分，但没有让读者串起同一个输入。
- **改法**　用文字表跟一个查询的可见位置、KV 头和物理页，依次链接专题，FP8 另列精度路线。
- **验收**　能按逻辑位置、头号和物理位置分开排查。　同读 [因果遮蔽与 Masking](#p31)

<a id="p31"></a>

### 31　因果遮蔽与 Masking

**修订稿**　[因果遮蔽与 Masking](../../content/flashattention/06-advanced-features/01-causal-and-masking.md) · 1 张状态图、1 张独立 SVG

原审查 P0 · 正文 · 理解算子变体

**查询比缓存短时，因果对角线应该落在哪里？**

- **现状**　[L101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L101) 给出右下对齐公式，[L116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L116) 窗口缺长度偏移，[L219–224](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L219-L224) 又把 [256,512] 画到 511 就结束。
- **改法**　并列等长与 2×5，按偏移后的中心求窗口与因果交集，补含位置 512 的尾块，区分左侧距离和含当前项总数。
- **验收**　2×5 可见数为 4、5。等长输入位置 512、左距 256 时可见 257 项。　同读 [性能测试](#p39)

- **图 31.01 · P2 修改**　1. 概述（Mermaid · graph · [L27–50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L27-L50) · 8.49 / 3.86 px）<br>
  因果、局部与 softcap 并列，容易将分数变换理解为屏蔽规则。按决定可见集合与改变分数两组分类，给出组合次序。
- **图 31.02 · P1 合并**　2.1 基本原理（文本示意 · [L65–79](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L65-L79)）<br>
  字符矩阵只分计算和跳过，对角块内部仍需遮蔽。与下方 SVG 使用相同块尺寸，标出全可见、部分可见、全跳过三种状态。
- **图 31.03 · P1 修改**　2.4 因果遮蔽的块分类 · 因果遮蔽中的三种 KV 块（独立 SVG · [L124](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L124) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/fa-causal-tiles.svg) · 3 步 · 22.78 / 11.52 px）<br>
  6×6 等长例子不能说明对角线偏移。保留三种块，增加 2×5 对照，标出 j≤i+3 的边界，并把首行最后一格屏蔽。
- **图 31.04 · P0 重绘**　4.3 滑动窗口的块级优化（文本示意 · [L218–225](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L218-L225)）<br>
  可见范围含端点 512，图停在 511，且把完整落在窗口内的 256–383 标为部分有效。画五个 128 列块，前两块跳过，中间两块全选，最后只点亮位置 512，合计 257 个位置。
- **图 31.05 · P2 保留**　5.3 应用时序（文本示意 · [L258–260](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L258-L260)）<br>
  短链能表达先 softcap 再遮蔽的顺序。保留文本，旁注一个被屏蔽位置在 softmax 后贡献为零，避免重复画流程图。
- **图 31.06 · P1 重绘**　6.1 迭代分离（Mermaid · graph · [L292–298](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L292-L298) · 16 / 15.73 px）<br>
  图把 n_block_max 标成首个处理块，未区分排他上界与索引。按实际循环核对从上界减一开始，用水平块带区分右侧掩码、全可见和局部左边界。
- **图 31.07 · P1 修改**　7.3 使用场景（文本示意 · [L343–351](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/01-causal-and-masking.md#L343-L351)）<br>
  写最近 256 项，闭区间 [744,1000] 却有 257 项。标明窗口计数是否含当前项，保留 256 项则从 745 开始，另示 0 到 3 的 sink。

<a id="p32"></a>

### 32　KV Cache 与推理优化

**修订稿**　[KV Cache 与推理优化](../../content/flashattention/06-advanced-features/02-kv-cache-inference.md) · 1 张状态图、2 张独立 SVG

原审查 P0 · 正文 · 理解算子变体

**跨过页边界追加一个 token 时，谁更新页表与有效长度？**

- **现状**　[L115–120](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L115-L120) 三行预留减使用合计 3744 个位置，原文写成 3596。[L77–93](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L77-L93) 的追加、[L174](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L174) 的页映射与 [L254](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L254) 的拆分各讲一段，未跟踪同一个跨页调用。
- **改法**　先用长度 256 和页表 [3,1] 演示准备、写入、读取及调用方更新，再解释可选的拆分和旋转。
- **验收**　能指出位置 256 写到物理页 1 的偏移 0，下一轮长度为 257。　同读 [推理优化](#p38)

- **图 32.01 · P2 删除**　1. 概述（Mermaid · graph · [L31–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L31-L41) · 16 / 14.82 px）<br>
  六个互不相连的功能名缺少数据依赖。改成调用方准备、内核执行、返回后记账三列表，区分可选参数。
- **图 32.02 · P1 修改**　2.2 执行流程 · 追加一个 token，再用它计算注意力（状态 SVG · [L77–93](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L77-L93) · 3 步 · 17.91 / 15.11 px）<br>
  有效长度像是某个 token 下方的单元格，写完与调用方更新未分开。把长度设为独立标量，区分本轮已能看到三项和下轮调用前才递增。
- **图 32.03 · P0 修改**　3.1 动机（文本示意 · [L115–120](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L115-L120)）<br>
  三行分别空 1548、1948、248 个位置，合计 3744，图中写成 3596。统一按 2048 刻度画三条占用带，并给出总容量 6144、实际 2400、空闲 3744。
- **图 32.04 · P1 合并**　3.1 动机（文本示意 · [L124–129](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L124-L129)）<br>
  上图 C 用 1800 个位置，这里只列 5 页并留下继续分配，不能直接比较终态。接在预分配图下方，页长 256 时 A、B、C 分别需 2、1、8 页，共 2816 个位置，页尾剩 416。
- **图 32.05 · P2 保留**　3.3 PagedKVManager · 逻辑位置如何落到物理 KV 页（独立 SVG · [L174](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L174) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/fa-page-map.svg) · 3 步 · 22.78 / 11.52 px）<br>
  255、256、257 与物理页 3、1 的跳转明确。保留三帧与页长，在旁边写一次整除和取余，接入同一组追加示例。
- **图 32.06 · P2 修改**　4.1 问题（文本示意 · [L188–194](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L188-L194)）<br>
  形状对比只说一侧很大一侧很小，没有表示可拆的方向。画一行 Q 和分成两段的 K、V，标每段产生局部输出及归一化统计。
- **图 32.07 · P1 重绘**　4.2 Split-KV 方案（文本示意 · [L200–212](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L200-L212)）<br>
  四条分段线没有起止下标，combine 的输入也看不到每段归一化量。给 16 个位置画四段，每段输出局部 O 与 LSE，两者一起进入加权合并，注明最后一段不足时的有效长度。
- **图 32.08 · P1 合并**　4.3 num_splits_heuristic（Mermaid · graph · [L254–264](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L254-L264) · 11.9 / 5.41 px）<br>
  本图将 split 数写成容量相除，分块策略篇还有取整和其他条件。共用分块篇经版本核实的决策图，此处只展示一组解码输入的选择结果。
- **图 32.09 · P1 修改**　6.1 融合动机（文本示意 · [L316–324](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/02-kv-cache-inference.md#L316-L324)）<br>
  传统与融合路径都只描述 Q 和 K，V 写入容易被误解。分三行画 Q、K 经旋转，V 原样追加，显式标明 cache 存 K 与 V。

<a id="p33"></a>

### 33　GQA 与 MQA 实现

**修订稿**　[GQA 与 MQA 实现](../../content/flashattention/06-advanced-features/03-gqa-mqa.md) · 1 张 Mermaid、1 张独立 SVG

原审查 P1 · 正文 · 理解算子变体

**共享 KV 头和把多个 Q 头打包算，是否为同一件事？**

- **现状**　[L32–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L32-L54) 讲头关系，[L101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L101) 讲 tile，[L302](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L302) 又画一次共享读取，缺少同一语义下两种执行布局的直接比较。
- **改法**　固定四个查询头对应一个 KV 头，先讲输出独立，再比较打包前后的有效行、寻址和写回，标明 FA3 入口。
- **验收**　能说明打包可改变 tile 利用率，但仍有四个输出头。　同读 [Python API 参考](#p23)

- **图 33.01 · P2 合并**　1.1 MHA / GQA / MQA 的区别（Mermaid · graph · [L32–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L32-L54) · 16 / 8.53 px）<br>
  MHA、GQA 和 MQA 头映射与标准注意力篇重叠，编号还从 1 开始。统一从 Q0 开始，复用基础图，本篇突出 KV 组到 tile 的映射。
- **图 33.02 · P2 修改**　2.2 打包模式的核心思想 · 单 token decode 的 PackGQA（独立 SVG · [L101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L101) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/fa-pack-heads.svg) · 3 步 · 22.78 / 11.52 px）<br>
  单 token 的拼排直观，但空行代价没有量化。给出示意 tile 高度，比较四个独立 tile 和一块四行的有效比例，保持 O0 到 O3。
- **图 33.03 · P2 保留**　2.3 Tile 内的数据排布（文本示意 · [L121–130](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L121-L130)）<br>
  前 12 行索引已经能看出周期，但查一行需要竖向对齐。改成可滚动表，突出 idx=9 对应 m_idx=2 和 h_idx=1，把整除和取余写在行名旁。
- **图 33.04 · P1 重绘**　3.2 指针计算与线程协作（Mermaid · graph · [L183–203](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L183-L203) · 10.53 / 4.79 px）<br>
  多个除法和线程编号在流程中展开，难追踪同一行。给一个实际打包行号，依次算序列位置、组内头号和地址，再画线程间共享的值。
- **图 33.05 · P1 合并**　4.3 内存访问模式对比 · 四个 Q 头怎样取同一 KV 头（时序 SVG · [L302–322](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L302-L322) · 4 步 · 17.92 / 13.88 px）<br>
  头共享描述突然称定位共享页，混入无关的分页概念。把同一 KV 头被四行读取和四个结果分别写回并入打包图。
- **图 33.06 · P2 修改**　7.3 强制启用的场景（Mermaid · graph · [L495–510](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/03-gqa-mqa.md#L495-L510) · 14.58 / 6.63 px）<br>
  图将设备限定和启发式混排，手动指定与强制分支的关系未交代。标明所选 Hopper 源码版本，分开必须启用与按有效行比例选择的条件。

<a id="p34"></a>

### 34　FP8 支持

**修订稿**　[FP8 支持](../../content/flashattention/06-advanced-features/04-fp8-support.md) · 1 张状态图

原审查 P1 · 正文 · 理解算子变体

**权重转 FP8 时，偏移如何影响很小的指数值？**

- **现状**　[L90–110](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/04-fp8-support.md#L90-L110) 只切换 E4M3、FP32 和 BF16 标签，[L118](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/04-fp8-support.md#L118) 才提及小权重变零，缺数值对照。
- **改法**　用一对分数显示偏移前后指数和舍入结果，区分量化尺度、归一化和寄存器重排，明确 FA3 路径。
- **验收**　可定位发生低精度转换的阶段，并核对处理偏移后的输出误差。　同读 [性能测试](#p39)

- **图 34.01 · P1 重绘**　3.1 整体数据流 · Hopper 上 FP8 前向的中间表示（状态 SVG · [L90–110](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/04-fp8-support.md#L90-L110) · 4 步 · 17.91 / 15.11 px）<br>
  单列逐帧替换无法并排比较转换前后值。列同一小权重的原始值、带偏移值、低精度舍入值，区分矩阵输入和累加器类型。
- **图 34.02 · P2 修改**　7.3 数据流中的排列位置（Mermaid · graph · [L335–366](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/06-advanced-features/04-fp8-support.md#L335-L366) · 5.39 / 2.45 px）<br>
  排列、精度改变和矩阵乘全部用相同线框连接。分行标数值类型和元素位置，跟踪一个带编号的元素，指出哪次改变位置、哪次改变数值。

<a id="p35"></a>

## 35　使用教程

**修订稿**　[使用教程](../../content/flashattention/07-usage-tutorial/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**从跑通基础前向到测速，至少先验证哪些结果？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/_index.md#L9) 汇总训练、推理和测速，但三个阶段所需检查没有直接入口。
- **改法**　列基础数值、训练梯度、推理追加和计时前提的链接表即可。
- **验收**　走推理路线能先验证缓存，再进入计时。　同读 [Flash Attention 快速上手指南](#p06)

<a id="p36"></a>

### 36　基础用法

**修订稿**　[基础用法](../../content/flashattention/07-usage-tutorial/01-basic-usage.md) · 1 张独立 SVG

原审查 P1 · 正文 · 验证与计时

**三条长度不同的序列怎样拼成连续张量？**

- **现状**　[L303–305](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/01-basic-usage.md#L303-L305) 用 3、1、2，紧接着 [L312–329](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/01-basic-usage.md#L312-L329) 改成 100、200、150，读者无法用图逐项核对代码。
- **改法**　先用同一小例贯穿去 padding、累积长度和恢复形状，再展示大输入。把 FA3 控制项单列。
- **验收**　cu_seqlens 为 [0,3,4,6]，最大长度 3，第二条只取 [3,4)。　同读 [Python API 参考](#p23)

- **图 36.01 · P2 删除**　2. 核心 API 概览（Mermaid · graph · [L27–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/01-basic-usage.md#L27-L54) · 6.17 / 2.81 px）<br>
  函数清单与下表重复，箭头把稠密和变长接口画得像连续调用。保留选择表，列清输入布局、是否需要偏移和返回值。
- **图 36.02 · P2 保留**　4.2 因果对齐方式（文本示意 · [L182–188](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/01-basic-usage.md#L182-L188)）<br>
  2×5 的零一矩阵足以验证右下对齐。保留等宽小表，标每行计数 4、5，链接因果遮蔽专题的块级图。
- **图 36.03 · P1 修改**　7.1 为什么需要变长 API · 变长批次的 token 如何紧密打包（独立 SVG · [L305](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/01-basic-usage.md#L305) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/fa-unpad-pack.svg) · 3 步 · 22.78 / 11.52 px）<br>
  六个有效 token 很适合手算，但代码没有接续。保持 [3,1,2]，在图上常驻四个偏移，标出 B0 打包位置和恢复后对应槽位。

<a id="p37"></a>

### 37　训练集成

**修订稿**　[训练集成](../../content/flashattention/07-usage-tutorial/02-training-integration.md) · 1 张 Mermaid

原审查 P1 · 正文 · 验证与计时

**堆叠多个前置归一化 Block 后，最后一份残差怎样处理？**

- **现状**　[L195–231](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/02-training-integration.md#L195-L231) 的完整模型片段到实例化为止，循环传两份值，最后做加法，却没有一次前向与梯度核对。
- **改法**　缩为两层可运行样例，明确依赖和精度，展示输入、两个返回张量和末层归一化，再加入检查点。
- **验收**　能跑一次前向和反向，核对输出形状、梯度有限及残差合并次数。　同读 [Autograd 集成与编译支持](#p24)

- **图 37.01 · P1 重绘**　1. 概述（Mermaid · graph · [L26–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/02-training-integration.md#L26-L42) · 9.16 / 4.17 px）<br>
  两条集成路线只画组件堆叠，没有展示跨层残差。上方列函数式与模块式入口，下方放大两层 Block，分别跟踪 hidden_states 和 residual。

<a id="p38"></a>

### 38　推理优化

**修订稿**　[推理优化](../../content/flashattention/07-usage-tutorial/03-inference-optimization.md) · 1 张 Mermaid、2 张状态图

原审查 P1 · 正文 · 验证与计时

**预填充和每轮解码到底追加了哪些值，下一步从哪里写？**

- **现状**　[L175–195](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/03-inference-optimization.md#L175-L195) 构造后直接读私有频率缓存，还称 K、V 都旋转。[L303](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/03-inference-optimization.md#L303)、322 的残差未说明头维如何合并。
- **改法**　先验证一层无旋转追加，再正确构造旋转表，说明只旋转 Q 和 K。补输出投影或把生成循环标为伪代码。
- **验收**　逐轮核对长度、旋转后的 K 和原样 V，并检查残差两侧形状一致。　同读 [KV Cache 与推理优化](#p32)

- **图 38.01 · P1 修改**　1. 概述（Mermaid · graph · [L23–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/03-inference-optimization.md#L23-L41) · 12.53 / 5.7 px）<br>
  解码环只有读历史，没画新 K、V 的写入，首个输出的来源也不明。在预填充末尾标首次采样，循环内标按旧长度写入、读取及更新长度。
- **图 38.02 · P2 修改**　4.1 为什么需要 Paged KV Cache · 两条不等长序列怎样占用页池（状态 SVG · [L219–235](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/03-inference-optimization.md#L219-L235) · 3 步 · 17.91 / 15.11 px）<br>
  四槽教学模型与后面 256 槽代码的物理页编号不一致。保留小图，补 A、B 各自页表，另列真实算例映射，区分未使用槽与空闲页。
- **图 38.03 · P1 重绘**　6.1 原理 · 两个 split 的输出怎样合并（状态 SVG · [L372–388](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/03-inference-optimization.md#L372-L388) · 3 步 · 17.91 / 15.11 px）<br>
  局部输出一行最后从 2、6 换成加权贡献 0.5、4.5，计量对象变了。分开原权重和、归一化系数、局部输出与贡献，固定展示总和 5。
- **图 38.04 · P1 修改**　8.2 批量大小与 Split 平衡（文本示意 · [L479–488](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/03-inference-optimization.md#L479-L488)）<br>
  目标写 132 个 SM 的 2 至 4 倍，首例 8×16 仅有 128 个块。把启发式和示例分开，按同一公式列候选与总块数，再以设备测量决定取值。

<a id="p39"></a>

### 39　性能测试

**修订稿**　[性能测试](../../content/flashattention/07-usage-tutorial/04-benchmarking.md) · 1 张时间轴

原审查 P0 · 正文 · 验证与计时

**因果与滑动窗口同时打开时，该怎样计算有效 FLOPs？**

- **现状**　[L68–99](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/04-benchmarking.md#L68-L99) 等长 4 的平均可见数被算成 2，实际为 2.5。causal 分支还忽略 window_size。
- **改法**　先按每行可见范围与窗口的交集计数，再说明长序列近似。将有效工作量、设备耗时和实际执行指令分开。
- **验收**　验证 4×4 共 10 项，2×5 共 9 项，左距 1 的等长四行共 7 项。　同读 [常见问题](#p43)

- **图 39.01 · P2 重绘**　1. 概述 · 分开记录首次编译和热态 GPU 时间（状态 SVG · [L23–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/04-benchmarking.md#L23-L43) · 4 步 · 17.91 / 15.11 px）<br>
  四帧只轮换计时名称，主机同步和设备事件的范围看不见。画主机与 GPU 两条时间轴，标首次同步、预热区、事件对和采样次数。
- **图 39.02 · P1 修改**　4.4 结果输出格式（文本示意 · [L253–258](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/04-benchmarking.md#L253-L258)）<br>
  带精确耗时和吞吐的输出缺批量、头数、设备及数据来源，容易误作实测。注明仅示例或补齐环境记录，按相同 FLOPs 口径重算三行。
- **图 39.03 · P1 重绘**　8.1 影响性能的关键因素（Mermaid · graph · [L450–463](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/07-usage-tutorial/04-benchmarking.md#L450-L463) · 10.32 / 4.69 px）<br>
  越长越好、越大越好和固定精度排名没有给设备、输入和指标条件。改成控制变量表，逐项列固定项、改变项和观察的延迟、误差或有效吞吐。

<a id="p40"></a>

## 40　附录

**修订稿**　[附录](../../content/flashattention/08-appendix/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**论文结论、代码支持和常见报错应该分别去哪查？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/08-appendix/_index.md#L9) 只直接链接论文和 FAQ，漏掉前面的术语入口。
- **改法**　补术语表，按概念、论文与实际使用列三条文字导航即可。
- **验收**　从附录首页可以直接找到因果对齐的术语解释。　同读 [术语表](#p41)

<a id="p41"></a>

### 41　术语表

**修订稿**　[术语表](../../content/flashattention/08-appendix/01-glossary.md) · 正文与表格

原审查 P1 · 附录 · 按需查阅

**因果遮蔽中的 j≤i 在不等长时还成立吗？**

- **现状**　[L28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/08-appendix/01-glossary.md#L28) 在同一条定义里给出等长公式与右下对齐描述，未明示长度偏移，难与 FAQ 的参考代码对应。
- **改法**　先给 j≤i+Sk−Sq，再注明等长退化情形，配一个 2×5 可见性小表，链接 FAQ。
- **验收**　代入 Sq=2、Sk=5 可得首行看到 K0 到 K3。　同读 [标准 Attention 机制 - 理论基础](#p08)

<a id="p42"></a>

### 42　论文阅读指南

**修订稿**　[论文阅读指南](../../content/flashattention/08-appendix/02-paper-reading-guide.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**理解 FlashAttention 之前该先补哪条归一化公式？**

- **现状**　[L222–233](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/08-appendix/02-paper-reading-guide.md#L222-L233) 图列四步、文字列五步，单独的 Online Softmax 论文在图中缺失。
- **改法**　合并重复路线，每篇配一个阅读问题、原始论文入口和手册内的验证例子。
- **验收**　从在线归一化论文能直接找到两块数据的计算过程。　同读 [Online Softmax 算法详解](#p12)

- **图 42.01 · P2 删除**　5.1 入门路线（Mermaid · graph · [L222–227](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/08-appendix/02-paper-reading-guide.md#L222-L227) · 16 / 16 px）<br>
  入门图与紧随的有序清单不一致。保留含 Online Softmax 的清单，把每项变成可点击的阅读入口。
- **图 42.02 · P2 删除**　5.2 进阶路线（Mermaid · graph · [L239–245](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/08-appendix/02-paper-reading-guide.md#L239-L245) · 16 / 16 px）<br>
  进阶图与下面五项重复，无法直接打开资料。只保留链接表，给 CUDA、CuTe 和 Hopper 各注明要掌握的机制。

<a id="p43"></a>

### 43　常见问题

**修订稿**　[常见问题](../../content/flashattention/08-appendix/03-faq.md) · 正文与表格

原审查 P0 · 附录 · 按需查阅

**单 token 解码能直接按一半 KV 长度估算 FLOPs 吗？**

- **现状**　[L169](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/08-appendix/03-faq.md#L169) 对 causal 直接取 Sk/2，同页 [L245–256](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/flashattention/08-appendix/03-faq.md#L245-L256) 的右下对齐却表明 Sq=1 可见全部 K。
- **改法**　FAQ 共用性能测试篇的计数方法，列等长前向与单 token 解码两行对照表，文字即可。
- **验收**　Sq=1、Sk=8 应按 8 项计，等长 4 则按 10 项计。　同读 [性能测试](#p39)
