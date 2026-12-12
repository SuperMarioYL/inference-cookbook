# vLLM 文章与配图审查

[返回修订总览](README.md) · 修订 34 页，含原 P0 14 页 · 现有 2 张 Mermaid、46 张 SVG，共 189 个 SVG 步骤。

把生成一个输出、两条请求共享块、多个请求动态组批串成三次实验。先让读者在没有 GPU 的情况下算出结果，再定位真实调度与执行边界。以 vLLM 0.33.0 的 V1 路径为准，涉及实际回调的重点结论链接到对应源码。

**初读顺序**　[LLM 生成过程](#p13) → [注意力机制原理](#p11) → [KV Cache 概念](#p12) → [为什么需要 vLLM](#p05) → [连续批处理机制](#p19)

**深入阅读**　[运行 vLLM 服务与离线推理](#p21) → [从 HTTP 请求到第一个输出 token](#p26) → [调度器怎样安排一轮 token](#p18) → [执行器与 Worker](#p22) → [模型前向传播](#p23) → [采样过程](#p24) → [输出处理](#p25)

**本栏目录**　[栏目入口](#p01) · [扬帆起航](#p02) · [入门篇](#p04) · [深度学习基础](#p08) · [核心模块详解](#p14) · [代码链路分析](#p20) · [进阶主题](#p27) · [附录](#p31)

**原 P0 对照**　[注意力机制原理](#p11) · [KV Cache 概念](#p12) · [LLM 生成过程](#p13) · [PagedAttention 分页注意力](#p15) · [KV 缓存查询、分配和释放](#p16) · [调度器怎样安排一轮 token](#p18) · [连续批处理机制](#p19) · [执行器与 Worker](#p22) · [模型前向传播](#p23) · [采样过程](#p24) · [输出处理](#p25) · [从 HTTP 请求到第一个输出 token](#p26) · [投机解码](#p28) · [分布式推理](#p30)

以下记录保留修订前的标题、问题与原图编号，供逐项核对。每页的“修订稿”链接打开当前正文，行号和图源回到审查时的提交。字号是旧图在桌面和手机正文栏的估算中位数，单位为 px。原图合并、改画或改成表格后不再沿用旧编号。参见[复核方法](README.md#checks)。

<a id="p01"></a>

## 01　vLLM

**修订稿**　[vLLM](../../content/vllm/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**从哪里开始跟一条请求？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/_index.md#L8) 给了入口、生命周期和块池，与阅读指南路径重合，缺到达各站的判断依据。
- **改法**　保留三站导航，用短句列出模型名、请求 ID 和共享块号三份证据，文字即可。
- **验收**　能从首页选到查块引用的章节。　同读 [vLLM 0.33.0 阅读指南](#p03)

<a id="p02"></a>

## 02　扬帆起航

**修订稿**　[vLLM 0.33.0 阅读起点](../../content/vllm/00-overview/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**本栏源码对照哪个版本？**

- **现状**　[L2–7](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/00-overview/_index.md#L2-L7) 仅有“扬帆起航”和排序，侧栏缺技术含义。
- **改法**　标题改为“vLLM 0.33.0 阅读指南”，直接关联唯一子页，文字足够。
- **验收**　搜索版本能找到起点。　同读 [vLLM 0.33.0 阅读指南](#p03)

<a id="p03"></a>

### 03　vLLM 0.33.0 阅读指南

**修订稿**　[vLLM 0.33.0 阅读指南](../../content/vllm/00-overview/overview.md) · 正文与表格

原审查 P2 · 导读 · 选读与导航

**仅有 ARM CPU 能验证哪一段？**

- **现状**　[L7–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/00-overview/overview.md#L7-L14) 以单卡为默认，未区分能跑通的 HTTP 调用和需 CUDA 的设备路径。
- **改法**　补两行环境与可验证对象对照表，链接服务入口及 worker，省去重复路线图。
- **验收**　能区分短请求响应和 GPU 执行证据。　同读 [运行 vLLM 服务与离线推理](#p21)

<a id="p04"></a>

## 04　入门篇

**修订稿**　[入门篇](../../content/vllm/01-introduction/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**看到空位时，先学哪一章？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/_index.md#L9) 只提批处理，遗漏后续容量估算与进程边界。
- **改法**　用三句问答链接补位、显存和职责页，沿用 A、B、C，无需配图。
- **验收**　能从排队问题跳到对应章节。　同读 [为什么需要 vLLM](#p05)

<a id="p05"></a>

### 05　为什么需要 vLLM

**修订稿**　[为什么需要 vLLM](../../content/vllm/01-introduction/01-why-vllm.md) · 1 张状态图、2 张时间轴

原审查 P1 · 正文 · 初识引擎

**短请求结束后，余下轮次还能做多少工作？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/01-why-vllm.md#L6)、41 分别用剩 1 和 10 个 token 的短请求，[L79](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/01-why-vllm.md#L79) 把 GPU 利用率写成固定高低，容易把空位等同于设备空闲。
- **改法**　用同批 A、B、C 串起两组实验，先算位置再解释显存，性能留给挑战篇。
- **验收**　能算出 160 与 230 个输出，并说明为何不能推出每秒吞吐。　同读 [连续批处理机制](#p19)

- **图 05.01 · P1 重绘**　1.1 困境一 · 显存被严重浪费（Mermaid · graph · [L16–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/01-why-vllm.md#L16-L32) · 9.36 / 4.26 px · 深色节点需查对比度）<br>
  上一段按 512 KiB 算 100 个位置，图改用 100 MB，等宽框看不出浪费。按 4096 格画容量条，标 100 格实用 50 MiB，分开块内空闲与块间空洞。
- **图 05.02 · P2 保留**　1.2 困境二 · 静态批处理效率低下 · 静态批处理里的 140 个空位（时间轴 SVG · [L43–67](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/01-why-vllm.md#L43-L67) · 4 步 · 21.94 / 11.1 px）<br>
  10、50、100 轮揭示了固定位置的闲置时间，刻度可直接对照。沿用三个轨道，空白处标出 90 与 50，图注列 300−160＝140 个位置。
- **图 05.03 · P1 修改**　1.3 困境三 · GPU 利用率低（Mermaid · graph · [L82–105](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/01-why-vllm.md#L82-L105) · 5.16 / 2.35 px · 深色节点需查对比度）<br>
  输入、算子和输出按单线串联，无法支持 GPU 利用率高低判断。对齐一次预填充和一次解码，列处理位置数、权重和历史 KV 读取量，注明批大小。
- **图 05.04 · P1 重绘**　2.1 PagedAttention · 像操作系统一样管理显存（Mermaid · graph · [L134–169](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/01-why-vllm.md#L134-L169) · 8.02 / 3.65 px · 深色节点需查对比度）<br>
  三条请求先汇入一个块表再连六个块，找不到 A 的第二块。按请求列出 A→[0,3]、B→[1,4]、C→[2,5]，只高亮 A 的查表路径，另标两空块。
- **图 05.05 · P2 修改**　2.1 PagedAttention · 像操作系统一样管理显存 · 块长为 16 时，最后一块空多少格（状态 SVG · [L173–189](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/01-why-vllm.md#L173-L189) · 3 步 · 17.91 / 15.11 px）<br>
  16、17、100 三个边界很有用，但读者须从图注推断每列。固定“已用、容量、空余”表头，在跳到第 17 个位置时用 16 格小条标出新块余 15 格。
- **图 05.06 · P2 修改**　2.2 Continuous Batching · 连续批处理 · 连续批处理让 D、E 补入空位（时间轴 SVG · [L195–219](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/01-why-vllm.md#L195-L219) · 4 步 · 21.94 / 11.1 px）<br>
  D、E 的接替清楚，静态图与本图隔得远，读者得来回核数。两图放在相邻位置，共用 0–100 轴和请求颜色，第 100 轮列出多完成 40＋30 个输出。

<a id="p06"></a>

### 06　LLM 推理面临的挑战

**修订稿**　[LLM 推理面临的挑战](../../content/vllm/01-introduction/02-llm-inference-challenges.md) · 2 张状态图、2 张时间轴

原审查 P1 · 正文 · 初识引擎

**为什么 KV 池放得下 431 个请求，仍可能排队？**

- **现状**　[L14–27](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L14-L27) 把固定饼图比例当作通用结论，[L174](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L174) 的 64 GiB 算例才给出容量假设，[L452](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L452) 没说解码计时是否含首个输出。
- **改法**　先算固定权重和变长 KV，再谈调度与用户端延迟，和连续批处理篇共用一组时刻。
- **验收**　能区分池容量、完成速率、首个 token 和后续间隔。　同读 [KV Cache 概念](#p12)

- **图 06.01 · P1 重绘**　1.1 显存占用的组成（Mermaid · pie · [L14–19](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L14-L19) · 16.73 / 7.61 px）<br>
  45%、50%、5% 没有序列长度、并发和运行时测量条件。以同一 7B 模型画 1 与 32 条长 2048 的请求，KV 分别占 1 与 32 GiB，运行时另计。
- **图 06.02 · P1 修改**　1.4 KV Cache 的动态增长问题 · 采样结果在下一轮写入缓存（状态 SVG · [L100–116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L100-L116) · 3 步 · 17.91 / 15.11 px）<br>
  末帧 y 与已经写进缓存的 x 占同一列，容易误认为复写位置。加位置 4 一列，第一次生成的 x 始终在位置 3，y 标为待输入，缓存长度停在 4。
- **图 06.03 · P2 重绘**　1.5 显存碎片化详解（文本示意 · [L130–160](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L130-L160)）<br>
  十个等额申请的初态、填充、释放使用不同字符宽度，很难追踪空洞。固定十格地址，交替释放 A、C、E、G、I，标总空闲 5 GB 和最大连续 1 GB。
- **图 06.04 · P2 合并**　2.1 两阶段的计算特性（Mermaid · graph · [L184–204](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L184-L204) · 5.32 / 2.42 px）<br>
  预填充再解码的顺序已在首篇解释，仍看不到计算规模。并入下图，用 512 个提示位置采样出 x，再用 x 形成一个查询，标历史长度。
- **图 06.05 · P1 重绘**　2.2 计算密度分析（Mermaid · graph · [L230–246](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L230-L246) · 14.05 / 6.39 px · 深色节点需查对比度）<br>
  两个文本框由矩阵大小直接断言利用率，漏掉批量和设备条件。画 512×512 与 1×513 的逻辑分数区域，旁列读写对象，标明未必物化完整矩阵。
- **图 06.06 · P1 修改**　2.4 批处理如何提高效率（Mermaid · graph · [L272–290](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L272-L290) · 6.08 / 2.77 px · 深色节点需查对比度）<br>
  重复“读取 14GB”掩盖了理想复用假设与每条请求独有的 KV。共享权重带下排列 1 与 32 个输入，分别画每条历史 KV，说明分摊哪部分成本。
- **图 06.07 · P2 合并**　3.1 请求的动态特性（Mermaid · sequenceDiagram · [L300–322](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L300-L322) · 11.13 / 5.06 px）<br>
  时序图只问 B、C 要不要等，未给策略和入批时刻，长度与后图又不同。与后面的双槽时间线同用 A100、B200、C40，增加到达和准入标记。
- **图 06.08 · P2 修改**　3.2 异构性带来的挑战（文本示意 · [L335–346](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L335-L346)）<br>
  文本边框在窄屏占空间，当前输出量不足以判断本轮执行量。改为表格，保留各请求的输入和输出，另列本轮待算 token 及等待原因。
- **图 06.09 · P2 修改**　3.3 新请求要等多久 · B 占满 200 轮时，C 在哪里等待（时间轴 SVG · [L364–383](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L364-L383) · 3 步 · 21.94 / 11.1 px）<br>
  C 只在第 200 轮出现，排队时间全靠图注说明。在计算轨道下加 C 的等待带，标 0 入队、100 空位出现、200 准入和 240 结束。
- **图 06.10 · P1 重绘**　4.2 延迟（Latency） · 首个 token 花了多久（时序 SVG · [L410–434](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L410-L434) · 5 步 · 17.92 / 13.88 px）<br>
  等距消息展示不等长间隔，无法直接比较排队和输出间隔。用毫秒轴标 0、30、110、130、155，分别括出 TTFT 110 和两次间隔 20、25。
- **图 06.11 · P1 重绘**　4.4 指标之间的权衡（Mermaid · graph · [L461–485](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L461-L485) · 14.45 / 6.57 px · 深色节点需查对比度）<br>
  箭头把“增加 TTFT”连向“低延迟”，还把增大批量的结果写定。改为同一负载扫描批量时的记录表，列吞吐与首 token 分位数，标出延迟目标。
- **图 06.12 · P2 删除**　5. 挑战总结（Mermaid · graph · [L500–541](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L500-L541) · 8.54 / 3.88 px · 深色节点需查对比度）<br>
  末图将增长、碎片、预留画成必然因果，却没回答下一步查什么。用症状、需记录的值、后续章节三列表收尾，分别指向块表、调度和性能测量。

<a id="p07"></a>

### 07　vLLM V1 的进程与请求边界

**修订稿**　[vLLM V1 的进程与请求边界](../../content/vllm/01-introduction/03-vllm-overview.md) · 1 张时序图

原审查 P1 · 正文 · 初识引擎

**客户端发出的请求在哪个进程排队，谁把 ID 变成文字？**

- **现状**　[L8–19](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/03-vllm-overview.md#L8-L19) 把组件调用和跨进程通信画在一起，[L61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/03-vllm-overview.md#L61) 的数据表示未与交接点对应。
- **改法**　围绕一次在线请求区分 API 和 Core 的状态，补 worker 部署条件，衔接生命周期篇。
- **验收**　能沿请求和返回方向分别指出状态所有者。　同读 [从 HTTP 请求到第一个输出 token](#p26)

- **图 07.01 · P1 重绘**　开篇 · vLLM V1 的进程与请求边界（Mermaid · flowchart · [L8–17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/03-vllm-overview.md#L8-L17) · 8.47 / 3.85 px）<br>
  去程到 Worker，回程止于 Client，进程边界和传递对象都缺失。给单机配置分泳道，箭头标输入 ID、调度结果、采样 ID 与文本，补 Client 回到 API。
- **图 07.02 · P2 修改**　配置所有者（Mermaid · classDiagram · [L25–55](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/03-vllm-overview.md#L25-L55) · 11.09 / 5.04 px）<br>
  类字段列出五个配置对象，只连出三个，读者难区分节选与完整结构。只展开本节相关的上下文长度、缓存和单轮预算，箭头注明每项约束何时检查。

<a id="p08"></a>

## 08　深度学习基础

**修订稿**　[深度学习基础](../../content/vllm/02-dl-fundamentals/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**读懂 KV 需要先掌握哪些形状？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/_index.md#L9) 罗列学科，没指明各节联系。
- **改法**　用短表串起 ID 查表、头维度、因果可见区和每 token 字节数，引向生成过程。
- **验收**　能从不会估算 KV 回到头数说明。　同读 [LLM 生成过程](#p13)

<a id="p09"></a>

### 09　神经网络基础

**修订稿**　[神经网络基础](../../content/vllm/02-dl-fundamentals/01-neural-network-basics.md) · 1 张状态图

原审查 P1 · 正文 · 理解生成原理

**一串整数怎样变成下一词的概率？**

- **现状**　[L305–366](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L305-L366) 比核心数量后只计一次乘法，[L513–541](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L513-L541) 又把两个二维向量换成三个 4096 维向量，主例难复算。
- **改法**　先从两个 ID 做查表、线性层与概率计算，硬件计时移到独立练习，注明预热和重复。
- **验收**　读者可推导输入形状并手算一项输出。　同读 PyTorch · [nn.Module 教程](01-pytorch.md#p12)

- **图 09.01 · P2 修改**　1.2 人工神经元（Mermaid · graph · [L23–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L23-L46) · 14.29 / 6.5 px · 深色节点需查对比度）<br>
  输入指向权重再求和，边上没有乘积，偏置与权重作用易混。在线上写 x₁w₁ 等三个值，偏置只进求和点，给激活前后各一个可复算数值。
- **图 09.02 · P2 重绘**　2.3 激活函数对比（Mermaid · graph · [L151–163](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L151-L163) · 8.47 / 3.85 px）<br>
  “简单高效”“首选”等标签不展示函数形状。在同一坐标系画 ReLU、GELU、SiLU，圈出负半轴和零附近的差别，模型用法放图注。
- **图 09.03 · P2 重绘**　3.1 什么是张量（Mermaid · graph · [L179–189](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L179-L189) · 10.99 / 5 px）<br>
  标量到向量再到张量的箭头看起来像类型转换。用同一批数据分格展示标量、单条向量、二维表与批次，标出各轴长度和索引示例。
- **图 09.04 · P1 重绘**　4.3 为什么 GPU 适合矩阵运算（Mermaid · graph · [L305–331](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L305-L331) · 13.1 / 5.96 px · 深色节点需查对比度）<br>
  列 CPU 和 GPU 核心数没有解释一次矩阵乘法为何能分工。左侧画 A 的行和 B 的列，右侧高亮 C 的独立输出块，注明沿 K 维汇总。
- **图 09.05 · P2 修改**　5.1 网络结构（Mermaid · graph · [L377–428](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L377-L428) · 16 / 9.57 px）<br>
  全连接交叉线很多，难从图上找到每层参数量。保留首个神经元的三条输入线，其余换成宽度标记，逐层标权重矩阵与偏置形状。
- **图 09.06 · P2 修改**　6.1 什么是语言模型（Mermaid · graph · [L485–489](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L485-L489) · 16 / 7.34 px）<br>
  三个候选加省略号看不出余下概率质量和采样动作。改成候选条形图，单列其他 0.35，标出最高项和一次可能的非最高项采样。
- **图 09.07 · P2 修改**　6.3 Embedding · 两个 ID 怎样取得对应的词向量（状态 SVG · [L513–529](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L513-L529) · 3 步 · 17.91 / 15.11 px）<br>
  ID 2、5 的向量清楚，表格却把向量维度放在行上，与后文输出布局相反。左列词表行，右列按位置堆成 2×2，连线标出两行取值。
- **图 09.08 · P2 保留**　7.1 训练过程（Mermaid · graph · [L549–566](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L549-L566) · 8.13 / 3.7 px）<br>
  损失、梯度、更新权重形成完整回路，适合对照推理。将共同前向路径固定在上方，用虚线框圈出训练专用的损失和反向更新。
- **图 09.09 · P2 合并**　7.2 推理过程（Mermaid · graph · [L576–581](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/01-neural-network-basics.md#L576-L581) · 16 / 10.41 px · 深色节点需查对比度）<br>
  输入到输出三格不足以解释推理时哪些状态仍然改变。并入训练图，加一条固定权重、追加 KV 的输出分支，接到下一节 Transformer。

<a id="p10"></a>

### 10　Transformer 架构详解

**修订稿**　[Transformer 架构详解](../../content/vllm/02-dl-fundamentals/02-transformer-architecture.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 理解生成原理

**一个解码层里的残差和注意力怎样传到下一层？**

- **现状**　[L553–580](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L553-L580) 的完整代码引用本页未定义的 MultiHeadAttention，位置编码示例与后面的 RoPE 也没衔接。
- **改法**　固定一个预归一化解码层，接入下一篇定义或给完整最小例子，历史架构放旁注。
- **验收**　给定一批输入可跑通一层，核对两处残差形状。　同读 [注意力机制原理](#p11)

- **图 10.01 · P2 保留**　1.1 RNN/LSTM 的局限（Mermaid · graph · [L14–22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L14-L22) · 16 / 11.33 px）<br>
  四个隐状态串起来，能看出 h₄ 依赖 h₃。标出同层必须先后计算的路径，将四个位置与下一图对齐，比较最短依赖链。
- **图 10.02 · P1 重绘**　1.2 Attention 的突破（Mermaid · graph · [L41–51](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L41-L51) · 16 / 7.59 px）<br>
  双向全连没有自连接，容易套用到后文因果解码。并列全可见与下三角 4×4 图，高亮同一个查询能读的键，注明只讨论已给定输入。
- **图 10.03 · P2 修改**　2.1 原始 Encoder-Decoder 结构（Mermaid · graph · [L61–93](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L61-L93) · 15.75 / 7.16 px）<br>
  堆叠次数单独作为输出节点，读者难确定重复边界。框出重复的编码、解码层，跨注意力箭头标明编码侧 K/V 和解码侧 Q 的来源。
- **图 10.04 · P1 修改**　2.2 Decoder-Only 架构（现代 LLM）（Mermaid · graph · [L105–124](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L105-L124) · 4.26 / 1.94 px · 深色节点需查对比度）<br>
  在嵌入后统一写“加位置编码”，与本篇 Llama 示例容易混淆。注明此处架构选择，把 RoPE 画在块内 Q/K 投影之后，清楚区分词嵌入和旋转。
- **图 10.05 · P2 保留**　2.3 单层 Transformer Block 结构（Mermaid · graph · [L139–155](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L139-L155) · 6.54 / 2.97 px · 深色节点需查对比度）<br>
  两条旁路已能和代码里两次 residual 相加对应。沿旁路标 x、x₁，两个加号旁标相同形状，把后文预归一化代码行直接关联过来。
- **图 10.06 · P1 重绘**　4.3 RoPE（旋转位置编码）（Mermaid · graph · [L256–265](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L256-L265) · 16 / 10.2 px）<br>
  两条 R(pos) 箭头无法表达相对位置为何出现。在二维平面画 Q、K 各自转过 mθ、nθ，整体平移一个位置后比较夹角差。
- **图 10.07 · P2 合并**　5. Multi-Head Attention（Mermaid · graph · [L290–324](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L290-L324) · 7.07 / 3.22 px）<br>
  Q、K、V 拆头后反复连线，细算又在下一篇出现。本页仅留投影前后与拼接后的形状，拆头、点积和权重转到注意力篇同一张图。
- **图 10.08 · P2 修改**　6.1 基本结构 · 一个位置通过两层前馈网络（时序 SVG · [L347–367](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L347-L367) · 4 步 · 17.92 / 13.88 px）<br>
  把激活和线性层当作消息参与者，未直接呈现宽度如何变化。用一行向量表示同一位置，标扩维、逐元素激活和降维，旁列两次投影形状。
- **图 10.09 · P2 修改**　6.2 SwiGLU 变体（Mermaid · graph · [L389–398](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L389-L398) · 11.41 / 5.19 px）<br>
  门与上投影的两路已画出，乘号没有说明按元素相乘。在分叉处写两路宽度 11008，合流写逐元素乘，末端恢复 4096 并对照普通 FFN。
- **图 10.10 · P2 保留**　7.4 Pre-Norm vs Post-Norm（Mermaid · graph · [L494–511](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L494-L511) · 6.81 / 3.1 px · 深色节点需查对比度）<br>
  归一化相对加法的位置值得对照。两行复用相同输入、Attention 和加号坐标，只突出归一化移动，标出本例采用哪行。
- **图 10.11 · P1 重绘**　8.2 为什么残差连接重要（Mermaid · graph · [L532–544](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L532-L544) · 16 / 16 px）<br>
  LA 到 LB、LB 到 LC 重复连边，跨三层直达 y 的线没有加法节点。按每个子层输入绕过计算至加号的结构画三次，标出中间结果供下一层复用。
- **图 10.12 · P2 修改**　10.2 参数分布饼图（Mermaid · pie · [L608–614](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/02-transformer-architecture.md#L608-L614) · 16.18 / 7.36 px）<br>
  Norm 的 0.004% 扇形几乎不可见，旁文还将词表和输出头合并称嵌入。改用数值条并单列小项，说明是否共享输出权重，列总参数数和占比基数。

<a id="p11"></a>

### 11　注意力机制原理

**修订稿**　[注意力机制原理](../../content/vllm/02-dl-fundamentals/03-attention-mechanism.md) · 1 张状态图、1 张独立 SVG

原审查 P0 · 正文 · 理解生成原理

**掩码怎样把某一行分数变成可解释的权重？**

- **现状**　[L120–150](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L120-L150) 三个查询的点积均为 [1,1,2]，[L163–165](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L163-L165) 权重却不同。[L366–373](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L366-L373) 第三行掩码后权重应约为 0.27、0.33、0.40。
- **改法**　从一个查询手算到 V 加权，分清未掩码和因果案例，图和输出统一从算例生成。
- **验收**　复算每行总和为 1，未来权重为 0。　同读 FlashAttention · [标准 Attention 机制 - 理论基础](02-flashattention.md#p08)

- **图 11.01 · P2 修改**　1.1 人类注意力的类比（Mermaid · graph · [L16–23](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L16-L23) · 16 / 16 px）<br>
  “他”回指“张三”的连线混同了词序和实际模型权重。保留句子，用序号表示次序，另画虚线回指并注明是语义直觉，未测量某个头。
- **图 11.02 · P1 重绘**　1.2 从"全局视野"到"重点关注"（Mermaid · graph · [L29–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L29-L40) · 15.09 / 6.86 px · 深色节点需查对比度）<br>
  “固定窗口”和“注意力”两个框把窗口与注意力误画成互斥选择。在相同键序列上标出全因果和局部因果两种可见区，比较同一行能读几项。
- **图 11.03 · P1 修改**　2.3 计算步骤详解（Mermaid · flowchart · [L78–107](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L78-L107) · 15.27 / 6.94 px · 深色节点需查对比度）<br>
  张量尺寸和算式都有，缺少对一行如何变成输出的定位。高亮第 2 行 Q 与三个 K 的点积，连到同一行权重，再连到 V 的三行及加权结果。
- **图 11.04 · P0 修改**　2.5 注意力权重可视化（文本示意 · [L161–166](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L161-L166)）<br>
  前面三行点积相同，展示的第三行却偏向最后一列。按实际缩放后的 0.5、0.5、1 计算，三行都约为 0.2741、0.2741、0.4519。掩码另做一例。
- **图 11.05 · P2 重绘**　3.1 为什么需要缩放（Mermaid · graph · [L181–195](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L181-L195) · 16 / 16 px · 深色节点需查对比度）<br>
  “缩放后正常”的箭头未说明缩放为何有用，也未给可核对数值。固定一个较大点积差，列除以 √d 前后概率与最大项的变化，注明对训练的影响。
- **图 11.06 · P1 删除**　4.1 为什么需要多头（Mermaid · graph · [L214–222](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L214-L222) · 16 / 16 px）<br>
  把语法、语义、位置当作四个头的固定职责，没有该模型的观测。以不同投影能学到不同关注模式的一句话替代，若给实例需附层号与输入。
- **图 11.07 · P2 修改**　4.2 多头计算过程（Mermaid · graph · [L226–244](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L226-L244) · 13.84 / 6.29 px）<br>
  输入直接分头，漏掉投影和合并时维度的顺序。并列 Q/K/V 投影、重排成多头、分头计算和拼接，逐步标 B、H、S、D 四个轴。
- **图 11.08 · P1 修改**　5.1 为什么需要掩码 · 四个位置的因果掩码（独立 SVG · [L319](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L319) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/vllm-causal-mask.svg) · 4 步 · 22.78 / 11.52 px）<br>
  可见区逐行累积易懂，但遮掉的键如何使权重归零没有画出。保留四个位置，在 Q2 旁展开分数、屏蔽后的 −∞ 和重新归一化的三个概率。
- **图 11.09 · P2 合并**　5.2 掩码矩阵（文本示意 · [L335–341](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L335-L341)）<br>
  相同下三角矩阵在 SVG、代码和字符图中重复，代码输出还只留两行。恢复四行真实输出，并在 SVG 图例中将“读”对应 1、“×”对应 0。
- **图 11.10 · P0 修改**　5.3 应用掩码（文本示意 · [L362–374](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L362-L374)）<br>
  遮蔽后第三、四行的概率不对应上方分数。并排画分数和概率，第三行标 0.2693、0.3289、0.4018、0，第四行约为 0.1746、0.2133、0.2605、0.3516。
- **图 11.11 · P1 重绘**　6.3 长序列的挑战（Mermaid · graph · [L399–407](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L399-L407) · 12.91 / 5.87 px）<br>
  n² 个分数格被直接叫作计算量，漏掉头维度和算子差异。横轴序列长度，纵轴每头逻辑分数元素数，标出长度乘四时面积乘十六。
- **图 11.12 · P1 修改**　7.1 传统 MHA vs GQA（Mermaid · graph · [L430–445](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L430-L445) · 11.88 / 5.4 px）<br>
  仅画 Q 到 K，读者看不到同时共享的 V 与存储节省。固定四个查询头，右侧按 KV 对画四组与两组，标相同精度下每个位置字节比。
- **图 11.13 · P2 修改**　8.2 预览 · KV Cache 的作用 · 下一个位置怎样读取历史 KV（时序 SVG · [L476–500](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/03-attention-mechanism.md#L476-L500) · 5 步 · 17.92 / 13.88 px）<br>
  消息解释历史读取，缺可读历史和新写入位置的边界。沿用 Q3，标历史 K0–K2、本轮新增 K3/V3 和读取范围，衔接 KV 缓存篇。

<a id="p12"></a>

### 12　KV Cache 概念

**修订稿**　[KV Cache 概念](../../content/vllm/02-dl-fundamentals/04-kv-cache-concept.md) · 2 张状态图

原审查 P0 · 正文 · 理解生成原理

**缓存复用省掉了哪部分计算，每多一个位置要多少空间？**

- **现状**　[L298–307](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L298-L307) 从第 1 步的 10 开始递增，到第 N 步应为 N＋9，图中多算了一个位置。[L246–249](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L246-L249) 与 [L276–288](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L276-L288) 还混用 GiB、GB。
- **改法**　先作两轮投影与读取对账，再用同一模型算每个位置和每块容量，碎片处理移交分页篇。
- **验收**　能复算 512 KiB 每位置与 2048 位置的 1 GiB。　同读 [KV 缓存查询、分配和释放](#p16)

- **图 12.01 · P1 修改**　1.1 自回归生成的特点（Mermaid · sequenceDiagram · [L14–30](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L14-L30) · 16 / 9.43 px）<br>
  画成用户每轮重发变长文字，容易误认客户端负责循环。只保留一次用户提交和结果返回，把追加输出、再次前向放到引擎内部循环。
- **图 12.02 · P2 合并**　1.2 没有 KV Cache 时的重复计算（Mermaid · flowchart · [L42–74](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L42-L74) · 8.12 / 3.69 px · 深色节点需查对比度）<br>
  换用 Hello World 后，重复算 K/V 的连线多且难同有缓存的图比较。并到位置状态图，上排无缓存重算 a、b、x，下排仅新增 x，标次数。
- **图 12.03 · P2 保留**　2.1 核心思想 · 第二轮能省下哪些 K 和 V（状态 SVG · [L100–116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L100-L116) · 3 步 · 17.91 / 15.11 px）<br>
  三行位置清楚区分选出 x 和真正写入 KV 的时刻。保留首次写 a、b 与复用帧，给已缓存项加“读”标记，和新增项的“写”区分。
- **图 12.04 · P2 删除**　2.3 图解对比（Mermaid · graph · [L136–166](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L136-L166) · 7.15 / 3.25 px · 深色节点需查对比度）<br>
  四轮八组框重复前面的计算对照，未区分再次读取和重新投影。改用公式旁一行算式，无缓存四轮投影 1＋2＋3＋4，有缓存四轮新增 4 个位置。
- **图 12.05 · P1 重绘**　4.4 显存占用可视化（Mermaid · pie · [L276–281](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L276-L281) · 17 / 7.85 px）<br>
  单请求饼图将 1 GiB 缓存写成 1 GB，还把假定的激活值当成固定值。统一为 GiB，用相同横轴画权重与缓存两段，额外开销列为待测或明确假设。
- **图 12.06 · P1 合并**　4.4 显存占用可视化（Mermaid · pie · [L283–288](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L283-L288) · 16.79 / 7.64 px）<br>
  两张饼图的半径相同，隐藏了总容量随并发增加的幅度。与单请求并列，画 32 条独立序列的 32 GiB 缓存，权重带保持不变。
- **图 12.07 · P0 修改**　5.1 动态序列长度（Mermaid · graph · [L298–307](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L298-L307) · 16 / 16 px）<br>
  第 1 步为 10、第 2 步为 11，末步写 N＋10 多了一项。统一以第一次前向结束为第 1 步，标 10＋N−1，并同时显示刚采样但尚未写入的位置。
- **图 12.08 · P1 合并**　5.2 预分配策略的问题（Mermaid · graph · [L321–332](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L321-L332) · 16 / 9.94 px · 深色节点需查对比度）<br>
  分叉框无法表达 100 对 4096 的实际比例，单位又有十进制和二进制混用。复用入门篇容量条，以 2048 MiB 为总长，实用 50 MiB，剩余 1998 MiB。
- **图 12.09 · P1 修改**　5.3 显存碎片化（文本示意 · [L338–349](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L338-L349)）<br>
  四个已占区及一个空闲区不能说明空洞如何阻碍连续申请。在固定地址带上释放 B、D，标最大连续空闲与总空闲，区分预留浪费和外部碎片。
- **图 12.10 · P2 合并**　6.1 Prefill 阶段（Mermaid · flowchart · [L371–379](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L371-L379) · 16 / 14.04 px）<br>
  英文提示未标分词器便写为 5 个 token，无法同后图核对。改用 a、b 的教学输入，两处写缓存后连到 x 采样点，接下一轮图。
- **图 12.11 · P1 修改**　6.2 Decode 阶段（Mermaid · flowchart · [L390–405](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/04-kv-cache-concept.md#L390-L405) · 6.63 / 3.02 px）<br>
  图中出现 Q_new，却没有从新输入产生 Q 的箭头。从 x 分出 Q 与 K/V，旧缓存只读，K/V 追加到位置 2，输出 y 以后再回到循环入口。

<a id="p13"></a>

### 13　LLM 生成过程

**修订稿**　[LLM 生成过程](../../content/vllm/02-dl-fundamentals/05-llm-generation-process.md) · 1 张时序图、1 张状态图

原审查 P0 · 正文 · 理解生成原理

**输出上限为 1 时，模型还要做一次解码前向吗？**

- **现状**　[L238–245](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L238-L245) 已存首个输出却循环 max_tokens 次，[L540](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L540) 改为减一。[L191](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L191) 要求 position，[L542](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L542) 未传。[L202–218](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L202-L218) 还缺分头便沿第 2 维拼接历史。
- **改法**　统一从首次采样开始计数，补齐分头与位置形状，先由一条生成轨迹讲清停止，再接采样篇。
- **验收**　上限为 1 时普通生成只做预填充，遇 EOS 可提前退出。　同读 [采样过程](#p24)

- **图 13.01 · P2 修改**　1.1 完整流程图（Mermaid · sequenceDiagram · [L12–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L12-L43) · 9.85 / 4.48 px）<br>
  三个提示 ID 后直接给整段返回，读者不知第一个输出何时可用。让采样器输出 A 同时指向返回缓冲与下轮输入，用注记标明当前例子是否流式。
- **图 13.02 · P2 修改**　2.2 并行计算所有 Token（Mermaid · flowchart · [L80–103](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L80-L103) · 5.19 / 2.36 px · 深色节点需查对比度）<br>
  提示长度变成六个位置，流程未突出首个输出只取哪处结果。与后文四位置示例一致，把最后一行隐藏状态连向首轮 logits，四行均连到 KV。
- **图 13.03 · P1 修改**　3.1 单 Token 增量计算（Mermaid · flowchart · [L164–186](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L164-L186) · 16 / 9.64 px）<br>
  历史和新增投影都有，更新线绕回读取端容易把新 KV 拼接两次。区分读前长度 4、当前输入 A 和写后长度 5，标明拼接维是序列而非隐藏维。
- **图 13.04 · P2 重绘**　4.3 Temperature（温度）（Mermaid · graph · [L298–305](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L298-L305) · 16 / 8.08 px）<br>
  三个温度只配“尖锐”“平滑”，看不出候选概率变化多少。使用相同三项 logits，分别计算 T 为 0.1、1、2 的概率，用共用纵轴的条形图对比。
- **图 13.05 · P2 修改**　4.5 Top-p (Nucleus) Sampling（文本示意 · [L368–373](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L368-L373)）<br>
  字符箭头指向阈值附近，保留四项后没有展示重新归一化。将原概率、累积、是否保留、保留后概率按列对应，标 0.85 到 0.95 跨过 0.9，最后各项除以 0.95。
- **图 13.06 · P2 重绘**　4.6 采样策略对比（Mermaid · graph · [L377–391](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L377-L391) · 13.38 / 6.09 px）<br>
  将采样方法与事实问答、创作一一相连，容易误认为任务决定算法。固定同一分布，分别画温度缩放、top-k 和 top-p 筛选条件，列剩余候选。
- **图 13.07 · P1 修改**　6.1 Prefill vs Decode（Mermaid · graph · [L446–461](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L446-L461) · 10.93 / 4.97 px）<br>
  用两组复杂度代表整个阶段，未区分注意力工作量和实际设备读写。只对照单头逻辑分数数量与历史 KV 长度，单列权重访问和批量假设。
- **图 13.08 · P2 保留**　6.2 一个输出 token 什么时候进入缓存 · 哪一轮计算了刚采样出的 token（状态 SVG · [L475–491](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L475-L491) · 3 步 · 17.91 / 15.11 px）<br>
  4、5、6 的 KV 长度清楚展示采样与写入相差一轮。把此图提前到首段，标出若输出上限为 1，执行在 A 采样后结束的位置。
- **图 13.09 · P2 合并**　7.2 时序图 · 一次前向怎样接到下一次（时序 SVG · [L564–592](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/02-dl-fundamentals/05-llm-generation-process.md#L564-L592) · 6 步 · 17.92 / 13.88 px）<br>
  尾图又换两提示和 x、y，难逐项对照前图与伪代码。沿用四提示和 A、B 的状态图，把读旧 KV、写新槽和检查结束标在同一轮次下。

<a id="p14"></a>

## 14　核心模块详解

**修订稿**　[核心模块详解](../../content/vllm/03-core-modules/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**请求命中缓存后，哪些模块还要做事？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/_index.md#L9) 只有技术名，缺查询、分配、执行先后关系。
- **改法**　用一行文字给出管理器、块池、调度和连续批处理的阅读顺序，标不同问题的起读页。
- **验收**　能区分查命中和算本轮预算的入口。　同读 [PagedAttention 分页注意力](#p15)

<a id="p15"></a>

### 15　PagedAttention 分页注意力

**修订稿**　[PagedAttention 分页注意力](../../content/vllm/03-core-modules/01-paged-attention.md) · 1 张时序图、2 张状态图、1 张独立 SVG

原审查 P0 · 正文 · 理解引擎机制

**序列跨块后，怎样找到真正写入的物理位置？**

- **现状**　[L438–452](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L438-L452) 将 Free 和 Cached 画成互斥状态，[块池归还逻辑](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py#L825-L847)会将仍保留哈希的零引用块放回空闲队尾。[L180–189](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L180-L189) 也把教学张量称为实际布局。
- **改法**　固定块长 16 和一张表演算读写，另列选定后端的布局与证据。释放图分开标引用数和缓存索引，再衔接块池篇。
- **验收**　位置 15、16、35 可分别算得槽 95、32、131。　同读 [两个请求如何共享和释放 KV 块](#p17)

- **图 15.01 · P2 合并**　1.1 连续内存分配的要求（文本示意 · [L22–31](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L22-L31)）<br>
  独立的连续空间示意和后面碎片案例分开，读者要重新识别请求。作为 T1 首帧，固定 8 GB 地址轴，按 A、B、C 各占 2 GB 标注。
- **图 15.02 · P1 重绘**　1.2 显存碎片化图解（Mermaid · graph · [L37–64](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L37-L64) · 12.13 / 5.52 px · 深色节点需查对比度）<br>
  三组独立方框没有固定地址，无法直观看出两个 2 GB 空闲区为何放不下 3 GB。沿原轴逐帧释放 B、申请 D，标连续上限，再示范按块可用的两段。
- **图 15.03 · P2 修改**　2.1 灵感来源 · 操作系统虚拟内存（Mermaid · graph · [L82–97](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L82-L97) · 12.56 / 5.71 px）<br>
  操作系统类比只有名词对应，未说明 offset 在映射后是否变化。选逻辑页 1、偏移 0，映射到页 2，随后转入 token 位置 16 的算例。
- **图 15.04 · P2 删除**　2.3 核心改进（Mermaid · graph · [L119–137](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L119-L137) · 16 / 16 px · 深色节点需查对比度）<br>
  “大量浪费”和分页优势重复前文，缺少尾块余量。用同一请求长度和上限补一行容量差，把跨边界的变化交给最后的尾块图。
- **图 15.05 · P1 重绘**　3.2 Block 的存储内容（文本示意 · [L164–178](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L164-L178)）<br>
  逐 token 罗列所有层和头，容易被读作物理内存顺序。先画逻辑 16 槽，再放大一个层的一组 KV 头，注明实现布局需按后端核实。
- **图 15.06 · P2 合并**　3.3 Block Table（块表）（Mermaid · classDiagram · [L194–202](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L194-L202) · 16 / 13.52 px）<br>
  单类框并未展示查表过程，教学方法名也可能被当成稳定 API。与块表实例并排注明输入逻辑索引、返回物理 ID，源码符号另给版本链接。
- **图 15.07 · P2 合并**　3.3 Block Table（块表）（文本示意 · [L206–217](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L206-L217)）<br>
  字符箭头与后面逐帧块表重复，逐行解释再复述一次。用 [5,2,8,12] 作寻址图固定表头，保留可复制的四元素列表供读者演算。
- **图 15.08 · P2 修改**　3.4 Slot Mapping（槽位映射） · 逻辑位置怎样换成物理槽位（独立 SVG · [L241](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L241) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/vllm-slot-address.svg) · 4 步 · 22.78 / 11.52 px）<br>
  位置 15 到 16 的槽号跳变很有价值，但表下只见算式。增加按物理编号排布的槽格，同步高亮 P5 末格和 P2 首格，显示 95 跳到 32。
- **图 15.09 · P1 重绘**　4.1 减少显存碎片（Mermaid · graph · [L249–268](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L249-L268) · 16 / 7.37 px · 深色节点需查对比度）<br>
  左侧用 GB 右侧用块数，却没给一块多少字节，无法比较。以 512 KiB 每位置和 16 位置每块换算，左右都列同一请求的 MiB 数和未用空间。
- **图 15.10 · P1 修改**　4.2 按需分配 · 越过第 16 个位置时分配新块（时序 SVG · [L272–296](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L272-L296) · 5 步 · 17.92 / 13.88 px）<br>
  第二块在此处取 8，而前一节 A 的映射为 [5,2,8,12]，无切换提示。沿用 A，追加物理块 2，标第 17 个位置的偏移为 0，物理槽为 32。
- **图 15.11 · P1 重绘**　4.3 支持 Copy-on-Write（Mermaid · graph · [L302–333](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L302-L333) · 11.53 / 5.25 px · 深色节点需查对比度）<br>
  共同整块后各自分配新块，图里没有发生写时复制。改题为整块共享和后缀分配，两行分别标 [0,1,2,10] 与 [0,1,2,15]，另核实复制路径。
- **图 15.12 · P1 修改**　5.1 写入 KV Cache（Mermaid · sequenceDiagram · [L356–367](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L356-L367) · 11.96 / 5.44 px）<br>
  把块表当作主动应答 slot_mapping 的组件，131 的来历靠回忆。分清准备索引和执行写入，标位置 35→块 8 偏移 3→槽 131，后端接收索引。
- **图 15.13 · P1 重绘**　5.2 读取并计算 Attention（Mermaid · flowchart · [L371–395](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L371-L395) · 16 / 8.13 px）<br>
  图里 V 的去向缺失，看不出逻辑历史与物理存储次序为何能不同。按 P5、P2、P8 依次取值，K 连到点积，V 连到加权和，末块限可用位置。
- **图 15.14 · P0 重绘**　6.1 块的生命周期（Mermaid · stateDiagram-v2 · [L438–452](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L438-L452) · 16 / 10.58 px）<br>
  图将零引用和已缓存分为互斥状态，按本版块池，二者可以同时成立。对同一物理块并列引用数、是否入空闲队列和是否有哈希，分支画命中和覆盖。
- **图 15.15 · P2 修改**　6.3 块增长过程 · 第 33 个 token 写到哪里（状态 SVG · [L467–483](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L467-L483) · 3 步 · 17.91 / 15.11 px）<br>
  逻辑块 2 已显示，没说第 33 个位置落在哪个物理槽。加一行物理块 [5,2,8]，末帧圈出块 8 偏移 0，写入槽 128。
- **图 15.16 · P2 保留**　8.2 尾块随序列长度变化 · 同一个请求的尾块能空多少（状态 SVG · [L534–550](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/01-paged-attention.md#L534-L550) · 3 步 · 17.91 / 15.11 px）<br>
  35、48、49 跨过一次完整块边界，剩余比例有具体分母。保留示例和数字，空闲格另标 13、0、15，说明比例相对已分配槽总量。

<a id="p16"></a>

### 16　KV 缓存查询、分配和释放

**修订稿**　[KV 缓存查询、分配和释放](../../content/vllm/03-core-modules/02-kv-cache-manager.md) · 1 张时序图、1 张状态图、1 张独立 SVG

原审查 P0 · 正文 · 理解引擎机制

**为什么长度 32 的相同提示，整块命中可能只有 16？**

- **现状**　[L22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/02-kv-cache-manager.md#L22) 的 SVG 第二帧写“窗口左移”，数字却从 1–4 变成 2–5。[L16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/02-kv-cache-manager.md#L16) 提出整块命中边界，到 [L84–93](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/02-kv-cache-manager.md#L84-L93) 才给断言。
- **改法**　更正窗口移动方向，标明整块移出时刻。把算例放在[查询上限](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/kv_cache_manager.py#L295-L307)旁，先算长度减一再向下对齐。
- **验收**　32、35 长度的本地命中为 16、32。窗口到 3–6 时块 A 才完全移出。　同读 [两个请求如何共享和释放 KV 块](#p17)

- **图 16.01 · P0 修改**　全注意力和滑动窗口为何分组 · 同一条序列，两种可见范围（独立 SVG · [L22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/02-kv-cache-manager.md#L22) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/vllm-hybrid-window.svg) · 3 步 · 23.79 / 12.04 px）<br>
  SVG 第 42 行写从 1–4 到 2–5，第 67 行却说窗口左移。改为右移，标明左边界 1→2→3。块 A 完全不可读时注明物理归还另受引用约束。
- **图 16.02 · P1 重绘**　调度层如何访问物理块（Mermaid · graph · [L30–56](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/02-kv-cache-manager.md#L30-L56) · 15.08 / 6.86 px · 深色节点需查对比度）<br>
  管理器用一条虚线直达 Runner，将块 ID 的传递与函数调用混合。先画查询、分配、释放由调度器调用，再经调度结果到 worker，标组号和块号。
- **图 16.03 · P2 修改**　为什么块键必须包含历史前缀 · 相同后缀为什么会得到不同缓存键（状态 SVG · [L62–78](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/02-kv-cache-manager.md#L62-L78) · 3 步 · 17.91 / 15.11 px）<br>
  末列用难分辨的组合下标表示两份 z，输入相同这一点不直观。把 token 和父键分两行，末列都写 z，突出父键 x、y 不同导致的结果差异。

<a id="p17"></a>

### 17　两个请求如何共享和释放 KV 块

**修订稿**　[两个请求如何共享和释放 KV 块](../../content/vllm/03-core-modules/03-block-pool.md) · 1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 理解引擎机制

**为什么一个空闲块仍可命中，下次申请后却可能消失？**

- **现状**　[L8–19](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/03-block-pool.md#L8-L19) 用 P0、P1，[L68–104](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/03-block-pool.md#L68-L104) 改用 X，两种事件顺序藏在文末，读者难同时追引用和索引。
- **改法**　从 P0 归还开始，对照[命中摘链](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py#L792-L808)与[重用移除旧键](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py#L721-L731)两路，再解释为何用双向链表。
- **验收**　能在每步给出引用数、队列成员和哈希是否存在。　同读 [PagedAttention 分页注意力](#p15)

- **图 17.01 · P2 修改**　开篇 · 两个请求如何共享和释放 KV 块 · 两条请求如何共享前 32 个 token（独立 SVG · [L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/03-block-pool.md#L8) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/vllm-blocks.svg) · 4 步 · 23.79 / 12.04 px）<br>
  共享引用 1→2→1→0 很清楚，但归零后的旧哈希只在图注。添加哈希索引和可分配两行，末帧同时显示零引用、仍命中及可重新分配。
- **图 17.02 · P2 重绘**　为什么空闲队列使用双向链表（Mermaid · graph · [L25–48](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/03-block-pool.md#L25-L48) · 16 / 16 px · 深色节点需查对比度）<br>
  八条双向边描出静态链表，最关键的摘除中间节点没有发生。用前后两帧画 A、P0、C，命中 P0 后突出 A.next 与 C.prev 的新指向。
- **图 17.03 · P1 修改**　一条前缀的两个索引 · 旧前缀何时失去物理块 X（时序 SVG · [L68–88](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/03-block-pool.md#L68-L88) · 4 步 · 17.92 / 13.88 px）<br>
  只演示块被另一个请求取走，看不出次序一换结果会怎样。同一初态画两支，先 touch 保留旧键或先分配移除旧键，两支标下一次查询结果。

<a id="p18"></a>

### 18　调度器怎样安排一轮 token

**修订稿**　[调度器怎样安排一轮 token](../../content/vllm/03-core-modules/04-scheduler.md) · 2 张状态图

原审查 P0 · 正文 · 理解引擎机制

**还有 token 预算时，请求在哪一步会被拦下？**

- **现状**　[L58](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/04-scheduler.md#L58) 写抢占后状态直接回 WAITING。[本版抢占逻辑](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L1817-L1843)先置 PREEMPTED、清计算进度，再放回等待队列。
- **改法**　固定 A、B、C，分别给充足和不足的块预算，用同表列请求状态、所在队列与调度输出。
- **验收**　能指出尚有预算但未入批的证据。　同读 [从 HTTP 请求到第一个输出 token](#p26)

- **图 18.01 · P1 修改**　开篇 · 调度器怎样安排一轮 token · 一轮 8 个 token 怎样分（状态 SVG · [L10–26](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/04-scheduler.md#L10-L26) · 3 步 · 17.91 / 15.11 px）<br>
  预算 8→6→0 直观，但 C 获准的另一个条件没有可见状态。并列剩余 token 与可用块，固定 C 需要一块，画块足够和没有块时的两种结局。
- **图 18.02 · P2 修改**　工作原理（文本示意 · [L38–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/04-scheduler.md#L38-L47)）<br>
  四行分块总长可核对，看不到对已有解码的影响。按轮次列 256、256、256、232 及累计完成量，另标余下预算可否供解码使用。
- **图 18.03 · P0 修改**　当 GPU 块分配不足（Mermaid · stateDiagram-v2 · [L53–63](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/04-scheduler.md#L53-L63) · 16 / 16 px）<br>
  抢占后回到等待队列，但枚举值为 PREEMPTED，不能直接改画成 WAITING。从 RUNNING 指向 PREEMPTED，另注已回等待队列，普通本地恢复时直接指回 RUNNING。

<a id="p19"></a>

### 19　连续批处理机制

**修订稿**　[连续批处理机制](../../content/vllm/03-core-modules/05-continuous-batching.md) · 1 张时序图、2 张时间轴

原审查 P0 · 正文 · 理解引擎机制

**第 101 轮还有谁在算，新请求一定能立刻加入吗？**

- **现状**　[L82](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L82) 写 D、E、C，[L101–102](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L101-L102) 却是 E、空、C。[L28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L28) 还将整批结束才能补位等同于才能回包，与挑战篇 [L385](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/01-introduction/02-llm-inference-challenges.md#L385) 不符。
- **改法**　统一五条请求的到达和生成长度，把客户端返回、准入与物理块回收分开讲。
- **验收**　D 从 51 到 100 共做 50 轮，第 101 轮仅 E 和 C 在运行。　同读 [LLM 推理面临的挑战](#p06)

- **图 19.01 · P1 修改**　1.1 什么是静态批处理（文本示意 · [L20–29](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L20-L29)）<br>
  静态批次例子把所有输出推迟到 C 完成，没给一次性返回的前提。改成到达、完成、可见结果和下一批准入四列，标 A 在第 50 轮已完成。
- **图 19.02 · P2 修改**　1.2 静态批处理的问题 · 固定批次的三个槽位（状态 SVG · [L33–53](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L33-L53) · 4 步 · 17.91 / 15.11 px）<br>
  第 51、101、201 轮只显示三个瞬时状态，等待长度靠推算。按轮数画三槽时间轴，注明 A、B 完成后的空位和 D、E 排队区间。
- **图 19.03 · P0 合并**　2.1 核心思想（文本示意 · [L72–84](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L72-L84)）<br>
  第 101 轮保留 D，与紧接着的状态图冲突。删去独立轮次文本，将 D 的 50 个输出和 E 的入批点写入同一条连续时间线。
- **图 19.04 · P1 重绘**　2.2 优势对比 · 相同三槽改为逐轮选批（状态 SVG · [L88–108](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L88-L108) · 4 步 · 17.91 / 15.11 px）<br>
  E 被放入第一槽，第二槽为空，前文没有交代 D 同时结束的条件。左右对照静态、逐轮两图，标 B、D 在 100 同时结束，101 轮 E 加入并空一槽。
- **图 19.05 · P2 修改**　3.2 动态请求管理（Mermaid · sequenceDiagram · [L150–180](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L150-L180) · 11.74 / 5.34 px）<br>
  用户直接进入 EngineCore，每轮成功入批，无法定位已排队但没被选中的请求。入口改为前端，新增候选等待分支，标 add_request、schedule 和完成回收的批号。
- **图 19.06 · P2 修改**　4.2 混合处理示意（文本示意 · [L256–267](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L256-L267)）<br>
  缩进按请求列输入，读者仍须心算每批消耗多少 token 预算。改为两轮行表，第一轮按 100+1+1 合计 102，第二轮加 D，注明可用上限后再判准入。
- **图 19.07 · P1 重绘**　4.3 好处（Mermaid · graph · [L271–289](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L271-L289) · 7.14 / 3.24 px · 深色节点需查对比度）<br>
  一侧两个请求，另一侧四个请求，图示不能推出后者用时短。同一 A、B、C、D 排两种计划，逐轮列 prefill 和 decode 工作量，时间需测量。
- **图 19.08 · P1 修改**　5.1 分块预填充（Chunked Prefill）（文本示意 · [L299–317](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L299-L317)）<br>
  1000 个位置分到 768 即止，E 刚出现也未记入本轮预算。画 A 四段 256、256、256、232 与其余请求并行，按列核对预算，并说明 E 从何时开始消耗位置。
- **图 19.09 · P1 删除**　6.1 吞吐量对比（Mermaid · graph · [L350–364](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L350-L364) · 16 / 16 px · 深色节点需查对比度）<br>
  100 与 300 req/s 无模型、并发、请求集和计时来源。换成同负载结果表，记录完成数、时间窗口和 TTFT，缺实测时仅演算空槽变化。
- **图 19.10 · P1 重绘**　6.3 GPU 利用率对比（文本示意 · [L376–384](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L376-L384)）<br>
  整条深色带写持续高效，无法从请求空槽推出实际 GPU 忙闲。共用批处理实例的轮次轴，逐槽展示空缺，只报告可数的槽位利用率，设备利用率留给实际采样记录。
- **图 19.11 · P1 修改**　9.1 连续批处理 + PagedAttention（文本示意 · [L512–519](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L512-L519)）<br>
  “立即释放”“无内存碎片”忽略共享引用与尾块余量。改为文字反例，B 仍引用 A 的前两块，35 个位置分配 48 格仍有 13 格未用。
- **图 19.12 · P2 合并**　9.2 连续批处理 + 前缀缓存（文本示意 · [L523–533](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/03-core-modules/05-continuous-batching.md#L523-L533)）<br>
  共同系统提示写了两遍，但没有说明第二次匹配发生在何时。并入前缀共享图，用 A 的可用块界线标出 B 能命中的时点，问题部分各自计算。

<a id="p20"></a>

## 20　代码链路分析

**修订稿**　[代码链路分析](../../content/vllm/04-code-walkthrough/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**从 HTTP 到模型的断点按什么顺序打？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/_index.md#L9) 承诺全流程，实际把生命周期放最后，读者第一次读时难定位所在进程。
- **改法**　文字列先读入口和全链路、再分查执行、采样、输出，直接给跳转。
- **验收**　能从首个增量异常选到前端处理页。　同读 [运行 vLLM 服务与离线推理](#p21)

<a id="p21"></a>

### 21　运行 vLLM 服务与离线推理

**修订稿**　[运行 vLLM 服务与离线推理](../../content/vllm/04-code-walkthrough/01-entry-points.md) · 1 张时序图

原审查 P1 · 正文 · 追踪请求源码

**怎样让服务返回第一个可见的文本增量？**

- **现状**　[L18–24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/01-entry-points.md#L18-L24) 是非流式命令，[L57–85](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/01-entry-points.md#L57-L85) 却追踪流式请求，[L39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/01-entry-points.md#L39) 的 CPU 实测又加了两个参数，直接复制不能对照。
- **改法**　分别列原始请求、CPU 实测体和流式差异，给无缓冲命令与实际事件结构，离线比较先对齐模板。
- **验收**　可独立读到模型名、首个非空增量和结束原因。　同读 [输出处理](#p25)

- **图 21.01 · P1 修改**　服务端如何向客户端推送增量 · 聊天请求 R7 的首个增量（时序 SVG · [L57–85](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/01-entry-points.md#L57-L85) · 6 步 · 17.92 / 13.88 px）<br>
  轨迹从 stream=true 开始，而相邻命令未开启，图中也未区分首事件与首段文字。加 R7 的请求体差异，返回箭头标 token ID、非空 delta 和 finish_reason，关联输出篇。

<a id="p22"></a>

### 22　执行器与 Worker

**修订稿**　[执行器与 Worker](../../content/vllm/04-code-walkthrough/02-executor-worker.md) · 2 张时序图

原审查 P0 · 正文 · 追踪请求源码

**调度结果怎样交到设备，返回时已经采样了吗？**

- **现状**　[L444–450](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/02-executor-worker.md#L444-L450)、475–476 把 logits 直接装入 ModelRunnerOutput。普通生成时[GPU runner](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_model_runner.py#L4233-L4252)保存状态并返回 None，[核心](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py#L677-L693)再调用 sample_tokens。
- **改法**　固定 gpu_model_runner.py 的单卡文本路径，分开初始化、执行和采样，按[返回类型](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/outputs.py#L267-L277)标请求索引与采样 ID。
- **验收**　同一配置下能对齐三个页面的返回类型和采样时刻。　同读 [模型前向传播](#p23)

- **图 22.01 · P2 修改**　1. Executor 与 Worker 的关系（Mermaid · graph · [L16–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/02-executor-worker.md#L16-L46) · 11.57 / 5.26 px · 深色节点需查对比度）<br>
  所有 worker 只有入边，读者无法知道哪份结果回到调度器。固定两卡例，边上标 SchedulerOutput 和返回对象，区分控制调用与设备集体通信。
- **图 22.02 · P2 修改**　3.1 类型对比（Mermaid · graph · [L138–153](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/02-executor-worker.md#L138-L153) · 15.83 / 7.2 px · 深色节点需查对比度）<br>
  类关系和部署建议用相似箭头，容易把典型场景当作选择条件。改为后端、进程组织、选择条件与日志证据表，区分显式配置和默认选择。
- **图 22.03 · P2 修改**　4.3 Worker 初始化流程 · 一个 CUDA worker 的启动次序（时序 SVG · [L363–383](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/02-executor-worker.md#L363-L383) · 4 步 · 17.92 / 13.88 px）<br>
  “准备运行”把载入权重与缓存就绪折成一步。保留 rank 0 启动次序，分列设备绑定、建通信组、加载权重、KV 就绪和首批提交。
- **图 22.04 · P0 重绘**　5.2 execute_model 流程（Mermaid · flowchart · [L455–477](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/02-executor-worker.md#L455-L477) · 16 / 14.55 px）<br>
  compute_logits 后直接返回 ModelRunnerOutput，与单卡普通生成的执行契约冲突。改画保存 logits、返回 None、核心调 sample_tokens，最后交回按请求索引组织的结果。
- **图 22.05 · P1 修改**　7.1 张量并行（Tensor Parallelism）（Mermaid · graph · [L538–553](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/02-executor-worker.md#L538-L553) · 11.6 / 5.28 px）<br>
  两个线性分片一律 AllReduce，没标输入是否也被切开。明确行并行示例，左侧分别给 X₀、X₁，局部积同形后求和，在两个 rank 上标结果。
- **图 22.06 · P2 保留**　7.2 流水线并行（Pipeline Parallelism）（Mermaid · graph · [L557–580](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/02-executor-worker.md#L557-L580) · 7.43 / 3.38 px）<br>
  四段各六层及相邻激活传递清楚，适合作为静态部署图。加注这是 24 层教学模型，用一条消息标注激活形状，时间安排链接流水线篇。
- **图 22.07 · P1 重绘**　7.3 collective_rpc 通信（Mermaid · sequenceDiagram · [L584–608](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/02-executor-worker.md#L584-L608) · 10.28 / 4.68 px）<br>
  环形三箭头容易被读作一次完整归约，RPC 又和卡间通信混排。上层画执行器发批收结果，下层用一个 collective 表示全组参与，注明选取返回值的条件。

<a id="p23"></a>

### 23　模型前向传播

**修订稿**　[模型前向传播](../../content/vllm/04-code-walkthrough/03-model-forward.md) · 1 张时序图、1 张状态图

原审查 P0 · 正文 · 追踪请求源码

**一个位置进入 Llama 后，在何处读旧 KV、写新 KV、取 logits？**

- **现状**　[L656–670](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L656-L670) 将 sample 放在 execute_model 里。普通单卡路径由[核心另调采样](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/core.py#L677-L687)。[L647–649](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L647-L649) 还省略了[注意力输出投影](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/models/llama.py#L224-L234)。
- **改法**　用同一批的输入、位置与块表逐步标形状，串起 QKV 拆头、旋转、注意力和输出投影，再回到单独采样。
- **验收**　可追一个位置到缓存槽，再找到对应的输出行。　同读 [采样过程](#p24)

- **图 23.01 · P2 修改**　1.1 Llama 模型结构（Mermaid · graph · [L18–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L18-L39) · 3.62 / 1.65 px）<br>
  整模型与单层图各自独立，不知道下图展开上图哪一步。把第 i 层用虚线连接到展开区，标返回隐藏状态的维度与输出头取用的位置。
- **图 23.02 · P1 修改**　3.2 前向传播数据流（Mermaid · flowchart · [L267–289](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L267-L289) · 3.84 / 1.74 px · 深色节点需查对比度）<br>
  长表达式挤在节点里，residual 的第二条流向埋在字符串中。分隐藏状态和残差两轨，首层初始化、后续融合两条路径汇合到相同输出对。
- **图 23.03 · P2 修改**　4.2 注意力计算流程（Mermaid · flowchart · [L385–414](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L385-L414) · 16 / 10.96 px）<br>
  Q 和 K 进同一 RoPE 框后只剩一条线，容易把二者理解为合并。保留旋转后的 Q、K 两支，V 独立直通，K/V 另连写槽，标查询头与 KV 头数。
- **图 23.04 · P1 重绘**　4.3 GQA (Grouped-Query Attention)（文本示意 · [L418–430](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L418-L430)）<br>
  K、V 各重复四次 k1、k2，读者容易按八份物理缓存计数。上排八个 Q 头，下排仅放两组实际 K、V，每四个 Q 头用括线指向同一组，标出共享比例。
- **图 23.05 · P2 修改**　5.2 SwiGLU 计算流程（Mermaid · flowchart · [L490–511](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L490-L511) · 16 / 12.26 px）<br>
  门控分支清楚，合并投影拆成两路的尺寸没有说明。在 gate_up_proj 后写 2I，分为 I 与 I，逐元素乘后经 down_proj 回到 H。
- **图 23.06 · P2 修改**　6.2 PagedAttention 后端 · 块表如何参与一次注意力前向（时序 SVG · [L553–577](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L553-L577) · 5 步 · 17.92 / 13.88 px）<br>
  “定位写入槽”和“按块表读取”只写概念，读写索引区别不具体。沿用位置 35 写槽 131，历史按 [5,2,8] 读取，突出最后一个块只取有效部分。
- **图 23.07 · P1 重绘**　7.2 QKV 投影的张量并行（Mermaid · graph · [L622–650](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L622-L650) · 8.2 / 3.73 px）<br>
  K、V 按 dim/4 切却没有各自总宽度，两个头组直接归约，缺输出投影。以 8 个 Q 头、2 个 KV 头和两卡演算，每卡 4Q、1KV，输出投影后才合并局部和。
- **图 23.08 · P0 重绘**　8. 完整前向传播流程（Mermaid · flowchart · [L656–695](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/03-model-forward.md#L656-L695) · 5.71 / 2.6 px）<br>
  子层图悬空，execute_model 内的 sample 与普通单卡生成的两次调用边界冲突。模型内部以展开线表示层循环，执行返回后再由核心调用 sample_tokens，标最终请求索引。

<a id="p24"></a>

### 24　采样过程

**修订稿**　[采样过程](../../content/vllm/04-code-walkthrough/04-sampling.md) · 2 张状态图

原审查 P0 · 正文 · 追踪请求源码

**同一组 logits 改温度后，候选概率和可采集合怎样变？**

- **现状**　[L210](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L210)、214 的四项概率之和分别只有 0.81 和 0.89。[L275](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L275) 的严格大于判断与 [L294](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L294) 累计恰好达到阈值就停止的例子不一致。
- **改法**　让同一算式生成表格与图，按[PyTorch 路径](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/sample/ops/topk_topp_sampler.py#L545-L565)补累计概率恰好到阈值的例子，再讲同批不同参数。
- **验收**　温度为 1 时首项约 0.5745，概率合计为 1，阈值 0.75 的等号有用例。　同读 [LLM 生成过程](#p13)

- **图 24.01 · P2 修改**　1. 采样在推理流程中的位置（Mermaid · graph · [L16–30](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L16-L30) · 8.42 / 3.83 px）<br>
  输入到 logits 的路径清楚，缺采样时哪些输入按请求而异。在采样器侧面补入每行温度、过滤条件与随机状态，标返回 ID 对应哪个请求。
- **图 24.02 · P1 修改**　3.2 采样流程图 · 同一组概率经过 top-k 和 top-p（状态 SVG · [L148–164](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L148-L164) · 3 步 · 17.91 / 15.11 px）<br>
  top-k、top-p 似连续执行，图上的概率在过滤后仍保持原值。从同一行分两路，k=2 重新归一为 0.625、0.375，p=0.9 标累计至 0.95。
- **图 24.03 · P0 重绘**　4.2 温度采样（Temperature Sampling）（文本示意 · [L202–215](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L202-L215)）<br>
  T=1 和 2 的概率和远离 1，舍入误差不能解释。对 [2,1,0.5,0.1] 重新算，T=1 约 [0.5745,0.2114,0.1282,0.0859]。
- **图 24.04 · P1 合并**　4.2 温度采样（Temperature Sampling）（Mermaid · graph · [L217–228](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L217-L228) · 16 / 10.23 px）<br>
  “尖锐”“平坦”只是上一段结果的定性复述。并入温度表，四个候选固定排序，三组柱首项分别约 0.828、0.575、0.406，统一纵轴。
- **图 24.05 · P1 修改**　4.4 Top-p (Nucleus) 采样（文本示意 · [L287–295](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L287-L295)）<br>
  箭头写首次达到 0.9，读者难和正文实现的严格比较逐项对账。在第四列同时标累计恰等于阈值及下一项的保留状态，另用可精确表示的阈值 0.75 校验等号。
- **图 24.06 · P2 保留**　7.2 批量处理流程 · 同一批里两个请求各自采样（状态 SVG · [L469–489](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/04-sampling.md#L469-L489) · 4 步 · 17.91 / 15.11 px）<br>
  A 贪心与 B 仅保留两个候选的区别已清楚。固定候选列 ID，保留 B 的抽样注明为一次可能结果，末帧将各自 ID 写回对应请求。

<a id="p25"></a>

### 25　输出处理

**修订稿**　[输出处理](../../content/vllm/04-code-walkthrough/05-output-processing.md) · 1 张时序图、1 张状态图

原审查 P0 · 正文 · 追踪请求源码

**一个新 token 什么时候才变成可发送的 SSE 文本？**

- **现状**　[L208–239](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/05-output-processing.md#L208-L239) 将字符串停止放在调度器并返回元组，实际[check_stop](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/utils.py#L98-L119)返回布尔值，[输出处理器](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/output_processor.py#L823-L833)在反分词时检查字符串。[L79](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/05-output-processing.md#L79) 的采样结果字段也和[类型定义](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/outputs.py#L267-L277)不符。
- **改法**　先分开 ID、长度和文本停止条件，再用一组可复验的分词与流式事件演示。补 L358–363 第二次解码回传。
- **验收**　能把返回的增量按顺序拼接，并识别空增量及结束事件。　同读 [从 HTTP 请求到第一个输出 token](#p26)

- **图 25.01 · P2 合并**　1. 输出处理在整体流程中的位置（Mermaid · graph · [L16–33](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/05-output-processing.md#L16-L33) · 7.26 / 3.3 px）<br>
  单线把停止检查全部放到反分词之前，后文还有一份完整流程。并入结尾的跨进程图，核心检查 EOS、停止 ID 与长度，前端反分词后检查停止字符串。
- **图 25.02 · P0 修改**　3.3 流程图（Mermaid · flowchart · [L244–268](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/05-output-processing.md#L244-L268) · 12.26 / 5.57 px）<br>
  图把 stop_string 归给调度器 check_stop，与当前版本的输出处理边界矛盾。画 EOS、停止 ID、长度的检查顺序，再另画反分词命中字符串如何改变结束原因。
- **图 25.03 · P1 重绘**　4.2 增量解码的必要性（文本示意 · [L320–332](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/05-output-processing.md#L320-L332)）<br>
  ID 995 与 0 的“wor”“ld”没有词表依据，半个英文单词并不足以证明不能发送。注明具体 tokenizer，给出可复验字节序列，列逐轮 ID、解码缓冲和新增文本。
- **图 25.04 · P1 修改**　5.1 流式输出架构 · 两个 token 写进同一个响应流（时序 SVG · [L340–364](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/05-output-processing.md#L340-L364) · 5 步 · 17.92 / 13.88 px）<br>
  第二个 i 只从核心送到输出处理，HTTP 随即发结束，少了中间两跳。补解码 i、送到 HTTP、客户端收到 i，最后独立画 finish_reason 和 [DONE]。
- **图 25.05 · P1 修改**　8. 输出处理完整流程图（Mermaid · flowchart · [L515–539](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/05-output-processing.md#L515-L539) · 16 / 10.74 px）<br>
  在线服务图用 LLMEngine 作中间层，与服务入口篇的 AsyncLLM 路径未对齐。按在线进程划分核心、前端处理器、HTTP，标 EngineCoreOutput 与 RequestOutput 的边界。

<a id="p26"></a>

### 26　从 HTTP 请求到第一个输出 token

**修订稿**　[从 HTTP 请求到第一个输出 token](../../content/vllm/04-code-walkthrough/06-request-lifecycle.md) · 1 张 Mermaid、1 张状态图

原审查 P0 · 正文 · 追踪请求源码

**A 正在解码，B 命中 32 个位置，首个新 token 如何回到各自连接？**

- **现状**　[L37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/06-request-lifecycle.md#L37) 把重新排队画成 PREEMPTED→WAITING，[普通本地恢复](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/sched/scheduler.py#L1557-L1573)识别 PREEMPTED 后直接置 RUNNING。[L16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/06-request-lifecycle.md#L16) 还把首字节作为首 token 的定位终点。
- **改法**　按请求 ID 列已算、调度、采样和可见文本时间，补两行共享前缀的输入拼接图。
- **验收**　能说明 A 占 1、B 占 3，客户端收到各自的增量。　同读 [调度器怎样安排一轮 token](#p18)

- **图 26.01 · P0 修改**　区分等待、运行和终止状态（Mermaid · stateDiagram-v2 · [L20–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/04-code-walkthrough/06-request-lifecycle.md#L20-L42) · 9.23 / 4.2 px）<br>
  图把回到等待队列等同于切换成 WAITING，普通恢复路径会丢掉“恢复请求”这一分类。改为 PREEMPTED→RUNNING，旁注明在等待队列停留，高亮普通首轮，远程 KV 和语法另列。

<a id="p27"></a>

## 27　进阶主题

**修订稿**　[进阶主题](../../content/vllm/05-advanced-topics/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**输出慢和单卡放不下模型，分别看哪篇？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/_index.md#L9) 并列技术名，未区分优化目标和适用条件。
- **改法**　用三行表列单步开销、精度与容量、并行通信，对应投机、量化和并行。
- **验收**　能根据已知瓶颈找到先测的指标。　同读 [投机解码](#p28)

<a id="p28"></a>

### 28　投机解码

**修订稿**　[投机解码](../../content/vllm/05-advanced-topics/01-speculative-decoding.md) · 1 张状态图

原审查 P0 · 正文 · 优化与并行进阶

**一轮验证通过几个候选，最终又提交几个 token？**

- **现状**　[L81–95](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L81-L95) 在 α=0.8、K=5 时求和应为 2.68928，写成了 3.2。[L524–534](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L524-L534) 还会给替代或 bonus，不能用通过数直接计算输出速度。
- **改法**　写明条件接受率恒定、忽略提前终止，分开通过和提交期望。L493 起的逐项匹配例要与[本版概率验证入口](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L250-L295)分开标注。
- **验收**　该简化例每轮期望提交 3.68928，耗时 1.5 倍时速度比约 2.46。　同读 [采样过程](#p24)

- **图 28.01 · P2 合并**　Decode 阶段的瓶颈（文本示意 · [L16–21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L16-L21)）<br>
  字符图将每次前向都标低利用率，没有并发和设备信息。只保留普通解码的串行依赖，作为对比图第一行，利用率改由实测记录。
- **图 28.02 · P1 重绘**　投机解码的核心思想（Mermaid · flowchart · [L29–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L29-L47) · 16 / 16 px）<br>
  三个草稿压成一个框，忽略提议成本，也未区分替代和额外输出。普通与投机两行按提交量对齐，标连续提议、一次验证、两项通过和一项替代。
- **图 28.03 · P2 修改**　支持的投机解码方法（Mermaid · graph · [L105–120](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L105-L120) · 8.44 / 3.84 px）<br>
  平铺方案名称，难判断要不要额外权重或目标模型特征。按草稿来源分组，旁列必需输入，并给固定版本配置入口，避免把列名当兼容清单。
- **图 28.04 · P2 修改**　核心代码结构（文本示意 · [L126–143](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L126-L143)）<br>
  静态目录树给出文件名，却未指明本例会经过哪些实现。换成提议、验证、提交三行源码索引，分别列版本路径、关键符号和输入输出。
- **图 28.05 · P1 修改**　Proposer 工作流程（Mermaid · sequenceDiagram · [L188–213](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L188-L213) · 8.29 / 3.77 px）<br>
  Cache 作为参与者却无消息，argmax 与前面用概率比验收的关系也未解释。注明该轨迹的提议方式，补槽位更新或删无用泳道，标第一次和剩余 K−1 次的输入。
- **图 28.06 · P1 修改**　EAGLE 方法原理（Mermaid · graph · [L407–428](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L407-L428) · 16 / 8.75 px · 深色节点需查对比度）<br>
  加号把特征与词嵌入的融合固定为相加，未交代具体 EAGLE 变体和位置。核对所用版本的融合运算，标第 t 个特征与下一个 ID 的对齐，输出连回验证方。
- **图 28.07 · P1 修改**　工作流程图解 · 在第 3 个草稿位置停下（状态 SVG · [L541–557](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L541-L557) · 3 步 · 17.91 / 15.11 px）<br>
  第三个拒绝的处理很清楚，但只见一条路径，无法解释期望值中的额外项。增加全部通过的对照，给输出行加第五格，分别写通过 2 提交 3、通过 4 提交 5。
- **图 28.08 · P2 修改**　树结构 Draft（Mermaid · graph · [L567–588](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/01-speculative-decoding.md#L567-L588) · 12.65 / 5.75 px · 深色节点需查对比度）<br>
  树上多个候选没有说明一次验证中哪些位置能互相看见。高亮一条从根到叶的保留路径，标兄弟不可见和丢弃分支，旁列验证用位置索引。

<a id="p29"></a>

### 29　量化技术

**修订稿**　[量化技术](../../content/vllm/05-advanced-topics/02-quantization.md) · 2 张状态图

原审查 P1 · 正文 · 优化与并行进阶

**低比特存储节约了多少空间，是否也会让当前设备更快？**

- **现状**　[L21–23](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L21-L23) 从理想权重直接推整机可用，[L502–521](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L502-L521) 切换压缩基准并给出缺环境的固定加速倍数。
- **改法**　分权重、激活、KV 三类列位宽与额外开销，选一层算误差，再补后端支持与同负载测量方法。
- **验收**　能算出 70B 裸 INT4 权重约 35 GB，并说出还需预算哪些项。　同读 SGLang · [量化](04-sglang.md#p28)

- **图 29.01 · P1 修改**　计算加速（Mermaid · graph · [L27–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L27-L39) · 16 / 16 px）<br>
  两条矩阵乘链只列精度，未交代输入转换、累加和输出成本。按选定内核列权重、激活、累加与返回数据类型，另标量化或解包发生位置。
- **图 29.02 · P2 重绘**　对称量化 vs 非对称量化（Mermaid · graph · [L66–77](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L66-L77) · 6.79 / 3.09 px）<br>
  整数范围与 zero point 靠文字并列，看不出零点平移的结果。共用一段浮点轴，对齐两组整数格，标零、截断端点和同一输入的反量化误差。
- **图 29.03 · P2 重绘**　量化粒度（Mermaid · graph · [L91–102](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L91-L102) · 10.79 / 4.91 px）<br>
  树形分类不能说明某个权重应取哪一个 scale。在相同 4×8 矩阵上分别框全张量、行通道和四元素组，列 scale 数量及存储代价。
- **图 29.04 · P2 修改**　动态 vs 静态激活量化 · 激活 scale 在什么时候产生（时序 SVG · [L232–252](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L232-L252) · 4 步 · 17.92 / 13.88 px）<br>
  静态与动态方案在同一序列连续出现，像同一次运行先后执行。并排两条独立路径，共用当前批输入，标出部署前校准与每批统计的不同成本。
- **图 29.05 · P1 重绘**　AWQ 原理（Mermaid · graph · [L272–279](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L272-L279) · 16 / 16 px）<br>
  从原始权重连到激活幅度，缺少产生校准激活的样本。补样本进入模型的支路，给一组输入与权重做反向缩放、舍入，比较点积误差。
- **图 29.06 · P1 修改**　GPTQ 原理（Mermaid · flowchart · [L318–324](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L318-L324) · 11.14 / 5.07 px）<br>
  从 W 单独得到 Hessian 的画法漏掉校准输入，误差补偿也没有去向。增加输入统计来源，放大两列，标首列舍入误差怎样改变尚未量化的一列。
- **图 29.07 · P2 修改**　Marlin 是什么（Mermaid · graph · [L349–358](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L349-L358) · 9.81 / 4.46 px）<br>
  “高效”标签独立悬挂，看不到量化权重怎样变成矩阵运算。用选定内核示意权重读入、解包缩放和累积，附条件，移除未经测量的速度结论。
- **图 29.08 · P1 重绘**　精度 vs 压缩率（Mermaid · graph · [L495–511](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L495-L511) · 16 / 8.45 px）<br>
  FP8 写 4 倍压缩，表中写 50% 节省，缺少分别参照的位宽。统一以 FP16 权重为基准，列 8 位和 4 位的理想比例 1/2、1/4，另列元数据。
- **图 29.09 · P1 修改**　选择合适的量化方法（Mermaid · flowchart · [L529–542](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/02-quantization.md#L529-L542) · 14.09 / 6.41 px）<br>
  仅按显卡类型和精度偏好分流，没有检查模型格式与可用 kernel。先查检查点格式和后端能力，再做容量与精度筛选，最后按同一请求集测速。

<a id="p30"></a>

### 30　分布式推理

**修订稿**　[分布式推理](../../content/vllm/05-advanced-topics/03-distributed-inference.md) · 1 张时序图、1 张状态图、1 张独立 SVG

原审查 P0 · 正文 · 优化与并行进阶

**四张卡做 TP×PP 时，各卡分别持有哪些参数和数据？**

- **现状**　[L78–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L78-L100) 同一 X 乘两个列分片后直接求和，行切也没拆输入。[L200–236](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L200-L236) 连换四段、三段和两段示例。
- **改法**　先手算可验证的行、列切分，再固定 TP=2、PP=2 追踪四卡，单列数据并行及 P/D。
- **验收**　各分片复原的结果等于单卡乘积，能圈出通信组和跨段消息。　同读 SGLang · [张量并行](04-sglang.md#p31)

- **图 30.01 · P2 删除**　分布式推理的目标（Mermaid · graph · [L27–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L27-L36) · 16 / 8.7 px）<br>
  容量、吞吐和延迟三个目标被画成分布式推理的必然收益。换成目标、可能成本与验证指标三列，注明通信可能抵消单卡计算节省。
- **图 30.02 · P2 重绘**　主要并行方式（Mermaid · graph · [L44–53](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L44-L53) · 16 / 8.08 px）<br>
  分支图只说切权重、层或副本，没有把三个选择落到同一模型上。用相同四卡网格分别画每层分片、连续层段和独立副本，标传递的对象。
- **图 30.03 · P0 重绘**　基本原理（Mermaid · graph · [L71–87](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L71-L87) · 16 / 12.03 px）<br>
  两卡都拿完整 X 后把 XW₁ 和 XW₂ 直接做 AllReduce，列分片无法由相加还原。列切输出沿列并排，需要整张量时收集。行切改成 X₁W₁＋X₂W₂。
- **图 30.04 · P0 合并**　列并行与行并行（Mermaid · graph · [L91–102](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L91-L102) · 6.76 / 3.07 px）<br>
  行并行公式漏了输入拆分，列并行又把收集写成每次必做。与上一图合成两个算例，标张量维度和下一层能否直接消费分片。
- **图 30.05 · P1 重绘**　通信原语 · 四个 rank 求和与收集（时序 SVG · [L166–190](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L166-L190) · 5 步 · 17.92 / 13.88 px）<br>
  四卡只有 GPU 0 画出贡献，求和与收集各只回一张卡。并列展示四行输入 1、2、3、4，左侧每行输出 10，右侧每行均为完整有序列表。
- **图 30.06 · P2 修改**　基本原理（Mermaid · graph · [L200–219](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L200-L219) · 11.1 / 5.05 px）<br>
  四个 stage 每段 16 层，与紧随的三段时间图、两段配置不一致。主例按两段各含两个 TP rank 画，标每段层范围和激活跨段传递。
- **图 30.07 · P2 修改**　流水线调度 · 三个微批穿过三段模型（独立 SVG · [L225](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L225) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/vllm-pipeline-slots.svg) · 5 步 · 22.78 / 11.53 px）<br>
  三批五时隙本身可验算，但图里的 GPU 被当成整段，难映射到两卡一段。用两条 stage 轨表示四卡配置，三批等时占四个时隙，标每段由哪两卡组成。
- **图 30.08 · P2 修改**　基本原理（Mermaid · graph · [L248–264](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L248-L264) · 16 / 9.64 px）<br>
  请求分到两卡之后没有展示每个副本的状态独立性。在各副本内画完整权重与自己的 KV，补按请求返回，标重复前缀切换副本的影响。
- **图 30.09 · P2 修改**　初始化流程（Mermaid · sequenceDiagram · [L338–369](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L338-L369) · 9.52 / 4.33 px）<br>
  四次重复初始化拉长时序，真正的组成员关系看不到。把相同步骤并行排列，给每个 rank 标 TP 和 PP 组，圈出进组完成后才能开始的动作。
- **图 30.10 · P2 合并**　Executor 类型（Mermaid · graph · [L389–398](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L389-L398) · 15.9 / 7.23 px）<br>
  执行器分类与代码链路篇重复，也未说明本例实际用哪种。保留当前部署选择的后端和可核对日志一行，其余链接执行器篇的条件对照表。
- **图 30.11 · P1 重绘**　Prefill-Decode 分离架构（Mermaid · graph · [L455–470](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/05-advanced-topics/03-distributed-inference.md#L455-L470) · 15.26 / 6.94 px）<br>
  仅有 P→传输→D，无法判断源块何时安全释放或 D 何时可读。分开请求控制和 KV 数据路线，标源块、目标分配、完成通知与首次使用，注明具体连接器。

<a id="p31"></a>

## 31　附录

**修订稿**　[附录](../../content/vllm/appendix/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**怎样从一个术语找到对应源码？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/appendix/_index.md#L9) 重述子栏目，没说明用哪份索引解决问题。
- **改法**　用“术语含义、断点入口、原始论据”三条文字直链，给一个块表查询示例。
- **验收**　按疑问能找到唯一首选入口。　同读 [术语表](#p32)

<a id="p32"></a>

### 32　术语表

**修订稿**　[术语表](../../content/vllm/appendix/glossary.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**AllGather 与 AllReduce 返回的数据有何不同？**

- **现状**　[L17–21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/appendix/glossary.md#L17-L21) 的定义缺输入输出实例，[L219](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/appendix/glossary.md#L219) 将采样和文本处理并列但未说明边界。
- **改法**　词条下加一行同输入的输出对照，近义词互链到并行、采样及输出篇，不另加图。
- **验收**　能从术语页跳到四卡数值示例。　同读 [vLLM 0.33.0 阅读指南](#p03)

<a id="p33"></a>

### 33　vLLM 0.33.0 源码索引

**修订稿**　[vLLM 0.33.0 源码索引](../../content/vllm/appendix/code-map.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**要看本轮命中和分配，从哪个函数进入？**

- **现状**　[L8–24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/appendix/code-map.md#L8-L24) 先列路径，后面按模块再列，缺关键方法和应该观察的值。
- **改法**　用同一索引表列问题、固定版本符号、关键字段和关联文章，保留目录作为分组。
- **验收**　能从查本地命中直接找到查询调用及返回长度。　同读 [从 HTTP 请求到第一个输出 token](#p26)

<a id="p34"></a>

### 34　参考资料

**修订稿**　[参考资料](../../content/vllm/appendix/references.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**哪些结论来自原论文，哪些需要比对当前实现？**

- **现状**　[L244–265](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/vllm/appendix/references.md#L244-L265) 学习路线缺章节锚点，末行 README 实际指向阅读指南。
- **改法**　按主题给论文、固定版本源码与解释页的对照表，修正返回文案，保留外部链接。
- **验收**　可从分页原理查到实验条件和当前实现两类证据。　同读 [vLLM 0.33.0 源码索引](#p33)
