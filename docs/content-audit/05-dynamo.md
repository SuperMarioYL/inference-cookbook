# NVIDIA Dynamo 文章与配图审查

[返回修订总览](README.md) · 修订 57 页，含原 P0 6 页 · 现有 3 张 Mermaid、47 张 SVG，共 212 个 SVG 步骤。

先让读者知道一个请求如何找到 worker，再解释路由、发现、缓存事件和字节传输。CPU 回显只覆盖通信。以 1.6.2 为主，集成示例按该栏的 vLLM 0.31.0 与 SGLang 0.5.21 解读，与独立引擎栏目分开。

**初读顺序**　[LLM 推理基础](#p07) → [一次请求穿过哪些组件](#p10) → [用 Python 注册流式 endpoint](#p48) → [如何从两名 worker 中选择 KV 路由目标](#p32)

**深入阅读**　[服务发现怎样维护实例集合](#p19) → [vLLM Worker 的启动、注册和执行](#p25) → [P/D 分离如何交接 KV](#p26) → [KV 事件如何更新路由视图](#p35) → [P/D 分离中的 NIXL 传输](#p42)

**本栏目录**　[栏目入口](#p01) · [扬帆起航](#p03) · [整体架构与设计理念](#p05) · [运行时层原理](#p12) · [LLM 推理层原理](#p20) · [KV Cache 管理与路由](#p28) · [分布式通信机制](#p36) · [Python SDK 原理](#p44) · [HTTP API 层原理](#p51)

**原 P0 对照**　[推理引擎原理](#p22) · [vLLM 技术解析](#p23) · [KV Cache 原理](#p30) · [优化技术综述](#p31) · [PyO3 绑定实现](#p47) · [流式响应处理](#p56)

以下记录保留修订前的标题、问题与原图编号，供逐项核对。每页的“修订稿”链接打开当前正文，行号和图源回到审查时的提交。字号是旧图在桌面和手机正文栏的估算中位数，单位为 px。原图合并、改画或改成表格后不再沿用旧编号。参见[复核方法](README.md#checks)。

<a id="p01"></a>

## 01　NVIDIA Dynamo

**修订稿**　[NVIDIA Dynamo](../../content/dynamo/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**不用 GPU 可以验证 Dynamo 的哪一段？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/_index.md#L8) 同段列出 echo、模型和路由，未区分每项需要的环境。
- **改法**　用三行小表列环境、入口与可见结果，无需另画图。
- **验收**　能选出两个 CPU 进程做回显并说出它未验证模型。　同读 [用 Python 注册流式 endpoint](#p48)

<a id="p02"></a>

### 02　NVIDIA Dynamo 1.6.2 章节目录

**修订稿**　[NVIDIA Dynamo 1.6.2 章节目录](../../content/dynamo/README.md) · 正文与表格

原审查 P2 · 导读 · 选读与导航

**我已经能生成文本，要查命中应该读哪章？**

- **现状**　[L8–18](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/README.md#L8-L18) 与各章导读逐句重复，定位问题还需通读七段。
- **改法**　保留总目录，改作症状与首查章节对照表，无需配图。
- **验收**　能从找不到模型、无首字、命中低分别跳到对应排查段。　同读 [NVIDIA Dynamo 1.6.2 阅读指南](#p04)

<a id="p03"></a>

## 03　扬帆起航

**修订稿**　[版本与起步实验](../../content/dynamo/00-overview/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**这个入口会教我启动服务还是读源码？**

- **现状**　[L2–7](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/00-overview/_index.md#L2-L7) 只有“扬帆起航”和排序信息，未给出目标。
- **改法**　改成有含义的阅读指南名称，文字直达第一项实验即可。
- **验收**　仅看侧栏也能找到版本及起步说明。　同读 [NVIDIA Dynamo 1.6.2 阅读指南](#p04)

<a id="p04"></a>

### 04　NVIDIA Dynamo 1.6.2 阅读指南

**修订稿**　[NVIDIA Dynamo 1.6.2 阅读指南](../../content/dynamo/00-overview/overview.md) · 正文与表格

原审查 P1 · 导读 · 选读与导航

**给定硬件，我应从哪一个实验开始？**

- **现状**　[L9–12](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/00-overview/overview.md#L9-L12) 将无 GPU 的入口排在分离部署之后，首次阅读易误判先决条件。
- **改法**　先列 CPU 回显、单机推理和双卡交接各自的前提与成功输出，再指向概念章节，表格足够。
- **验收**　读者能区分回显、出现模型和返回首个文本增量。　同读 [在本机启动 Dynamo frontend 和 worker](#p50)

<a id="p05"></a>

## 05　整体架构与设计理念

**修订稿**　[整体架构与设计理念](../../content/dynamo/01-architecture-overview/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**学部署前要先了解什么？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/_index.md#L5) 罗列背景、痛点与设计，未标明熟悉推理的读者从哪开始。
- **改法**　用两句文字分出基础补课和直接追踪请求的入口。
- **验收**　能跳过注意力推导直达系统架构。　同读 [一次请求穿过哪些组件](#p10)

<a id="p06"></a>

### 06　系统架构与部署模式导读

**修订稿**　[系统架构与部署模式导读](../../content/dynamo/01-architecture-overview/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**为什么这五篇要按这个顺序读？**

- **现状**　[L8–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/README.md#L8-L14) 目标是判断聚合或分离，目录只列篇名。
- **改法**　将问题拆成测延迟、认组件、选部署三步，篇名后加阅读所得，不用图。
- **验收**　能从首 token 慢找到测量与部署两篇。　同读 [聚合、P/D 分离与部署环境](#p11)

<a id="p07"></a>

### 07　LLM 推理基础

**修订稿**　[LLM 推理基础](../../content/dynamo/01-architecture-overview/01-llm-inference-basics.md) · 1 张时间轴

原审查 P1 · 正文 · 理解部署

**从发出请求到第三个 token，哪些时间属于预填充和解码？**

- **现状**　[L118–145](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L118-L145) 把一次性预填充和带宽瓶颈写死，[L170–176](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L170-L176) 才给适用条件，读者容易把典型情况当保证。
- **改法**　从末尾三次输出倒推时间与缓存变化，注意力推导移到补读框，衔接引擎的分块调度。
- **验收**　从 0、90、110、135 ms 算出 TTFT 90 ms、两段 ITL 20 和 25 ms。　同读 vLLM · [LLM 生成过程](03-vllm.md#p13)

- **图 07.01 · P1 重绘**　1.1 Self-Attention 机制原理（Mermaid · graph · [L32–49](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L32-L49) · 16 / 10.36 px）<br>
  Q、K、V 的算式连成一条长龙，没表现生成时能看见哪些位置。用三格因果矩阵标禁看区域，沿最后一行追到输出，突出复用的 K、V。
- **图 07.02 · P2 合并**　1.2 Multi-Head Attention（Mermaid · graph · [L61–75](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L61-L75) · 11.64 / 5.29 px）<br>
  四个 head 重复同一条线，读者看不到多头如何改变形状。并入投影图，用两头各 d 维、拼回 2d 的小例子标注拼接方向。
- **图 07.03 · P2 修改**　1.3 Transformer Decoder Layer（Mermaid · graph · [L86–99](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L86-L99) · 6.22 / 2.83 px）<br>
  残差线可保留，图中找不到哪部分状态会留到下一步。在注意力旁标每层的 KV 写入和下轮读取，FFN 与残差用灰色作上下文。
- **图 07.04 · P1 合并**　2.1 Prefill 阶段（Prompt Processing）（Mermaid · sequenceDiagram · [L127–138](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L127-L138) · 15.42 / 7.01 px）<br>
  首 token 在本图结束，下一图又启动循环，两图之间缺输入依赖。将提示、首次采样和下一步连在同一条时间轴，标明 The 下一轮才作为输入。
- **图 07.05 · P1 合并**　2.2 Decode 阶段（Token Generation）（Mermaid · sequenceDiagram · [L147–162](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L147-L162) · 14.59 / 6.63 px）<br>
  循环只画“读历史”和“输出”，上一步生成的 token 去向不明。接入预填充图，在相邻两轮之间标输入 token 和缓存长度从 n 到 n+1。
- **图 07.06 · P1 删除**　3.2 计算特性图解（Mermaid · graph · [L180–193](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L180-L193) · 7.05 / 3.2 px）<br>
  “批处理收益线性”和固定利用率推论没有对应测量，且丢失上表的条件。沿用特性表，在低并发、长提示两行各补要测的量，删去无条件因果线。
- **图 07.07 · P1 重绘**　3.3 KV Cache 的作用（Mermaid · flowchart · [L203–219](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L203-L219) · 14.79 / 6.73 px）<br>
  新 token 只生成 Q，读者无法解释缓存为何增长。横排三格历史 KV 和一格新 KV，同时标新 Q 读取四个位置及写入第四格。
- **图 07.08 · P1 重绘**　4. 关键指标定义 · 从客户端时钟读 TTFT 与 ITL（时序 SVG · [L234–258](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/01-llm-inference-basics.md#L234-L258) · 5 步 · 17.92 / 13.88 px）<br>
  图注说结果经前端，三次输出的箭头却从 Worker 直达客户端，等距行还掩盖时长。用客户端时钟画 0、90、110、135 ms，服务端分发另标观测点。

<a id="p08"></a>

### 08　行业痛点与解决方案

**修订稿**　[多轮对话为什么越等越久](../../content/dynamo/01-architecture-overview/02-industry-challenges.md) · 1 张状态图

原审查 P1 · 正文 · 理解部署

**多轮对话中能省掉多少重复计算？**

- **现状**　[L49–69](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L49-L69) 从三轮跳到十轮，随后逐个介绍五个系统，没再用原工作量判断方案。
- **改法**　以 500 起步、每轮加 200 为主线，算无缓存、完整复用和中途换实例三个场景，将产品介绍压成对照表。
- **验收**　能复算十轮 14000 对 2300 个输入位置并说明何时达不到。　同读 [如何从两名 worker 中选择 KV 路由目标](#p32)

- **图 08.01 · P2 修改**　相同 Prefix 的请求（文本示意 · [L28–33](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L28-L33)）<br>
  三条共同系统提示都只出现占位符，看不出浪费的规模。把相同部分长度定为 100，三行共用同一段底色，分别数三个冷前缀和一次冷、两次热时需计算的位置。
- **图 08.02 · P2 合并**　Multi-turn 对话场景（文本示意 · [L41–45](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L41-L45)）<br>
  三轮英语对话只展示追加语句，下一图却换成几百个 token 的数字。将三轮原文作为工作量表的行注，明确 500 和 200 是假定长度。
- **图 08.03 · P1 重绘**　Multi-turn 对话场景 · 三轮对话各要处理多少提示（状态 SVG · [L49–65](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L49-L65) · 3 步 · 17.91 / 15.11 px）<br>
  每帧仅显示一轮，累计 2100 对 900 只能靠图注得知。三列固定为轮次，用同尺度条带区分旧历史和新增，右侧同步展示两种累计值。
- **图 08.04 · P2 删除**　请求到达率的波动性（Mermaid · graph · [L89–96](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L89-L96) · 16 / 8.49 px）<br>
  100 QPS 连到高、5 QPS 连到低，缺容量基准，无法推断排队。用表列同一台机器在两档到达率下需要记录的队长与延迟，注明假设。
- **图 08.05 · P1 重绘**　2.1 vLLM · PagedAttention 与连续批处理（Mermaid · graph · [L116–127](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L116-L127) · 16 / 8.13 px）<br>
  逻辑块先汇入同一页表框，再散向物理块，无法逐项追踪。每个逻辑块单占一行，写出页表值和物理槽，展示逻辑相邻而物理离散。
- **图 08.06 · P2 删除**　2.2 TensorRT-LLM · 编译优化与量化（Mermaid · graph · [L145–153](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L145-L153) · 16 / 16 px）<br>
  模型转换流程与多轮对话重复量没有可读的对应关系。在方案表注明编译优化作用于后端计算，移除与本例无关的打包步骤。
- **图 08.07 · P2 修改**　2.3 SGLang · RadixAttention 与结构化生成（Mermaid · graph · [L165–176](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L165-L176) · 12.34 / 5.61 px）<br>
  系统提示下挂几个问题，分叉前能复用多少不直观。沿用前面的 500 个提示位置，把共享路径、三条私有后缀和分叉点分别标长。
- **图 08.08 · P1 修改**　2.4 DistServe · Prefill-Decode 分离（Mermaid · graph · [L189–196](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L189-L196) · 16 / 16 px）<br>
  P 到 D 只标 KV，何时能开始生成没有表现。标源端计算、交接字节与目标端等待，接到部署模式中的延迟拆分。
- **图 08.09 · P1 重绘**　2.5 Mooncake · 分布式 KV Cache（Mermaid · graph · [L208–220](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/02-industry-challenges.md#L208-L220) · 10.61 / 4.82 px）<br>
  从 GPU 一直溢出到对象存储的单向梯子看起来像必经写入顺序。按 Mooncake 章节区分可选存储层与实际读写路径，画一次主机副本回填。

<a id="p09"></a>

### 09　Dynamo 设计理念

**修订稿**　[Dynamo 设计理念](../../content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md) · 1 张时序图

原审查 P1 · 正文 · 理解部署

**增加路由或拆分 P/D 后，怎么判断值得？**

- **现状**　[L39–60](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L39-L60) 从语言特征推断确定延迟，[L214–234](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L214-L234) 又把多机分离加路由标为性能最优，缺工作负载。
- **改法**　保留开头的三个测量问题，用前文重复提示与冷请求解释取舍，删语言排行榜和口号式总结。
- **验收**　能列出命中收益不足以抵消排队和交接的条件。　同读 [一次请求穿过哪些组件](#p10)

- **图 09.01 · P2 合并**　1. 设计目标（Mermaid · graph · [L14–23](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L14-L23) · 16 / 9.68 px）<br>
  吞吐、延迟和弹性各自指向近义词，下面的验证表更有用。合并进表，每个目标对应一次受控对比和一个可观测指标。
- **图 09.02 · P2 合并**　Tokio 异步运行时（Mermaid · graph · [L78–90](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L78-L90) · 14.53 / 6.61 px）<br>
  任务 1 到 N 不能解释为何需要两个运行时，后章又重复画。仅保留运行时章节的主图，用同一推理请求和租约续期说明任务归属。
- **图 09.03 · P2 修改**　性能关键路径的取舍（Mermaid · graph · [L120–129](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L120-L129) · 16 / 8.18 px）<br>
  多条边都叫性能关键，无法看出一次 Python 调用的具体边界。用 echo 的字符串从 Python 进入绑定、交给 Rust 并返回异步流，标清转换点。
- **图 09.04 · P1 重绘**　3.1 分层解耦（Mermaid · graph · [L139–147](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L139-L147) · 9.62 / 4.38 px）<br>
  五层串接且边都叫接口，容易把依赖关系当作逐层经过的执行顺序。分开画 frontend 和 worker 两个进程，在共享运行时能力处标发现、RPC 和事件。
- **图 09.05 · P2 修改**　3.2 事件驱动 · 路由器怎样得知一个块出现又消失（时序 SVG · [L160–180](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L160-L180) · 4 步 · 17.92 / 13.88 px）<br>
  块 A 添加和移除讲得清楚，缺能看到过期估计的查询者。在驱逐和索引更新之间插入一次查询，对照本地已无 A 与索引仍有 A。
- **图 09.06 · P1 重绘**　3.3 零拷贝传输（Mermaid · graph · [L193–201](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L193-L201) · 16 / 16 px）<br>
  两块显存之间只写 RDMA，旁边称无需 CPU 和数据拷贝，消隐了控制操作。上下分层画注册、提交、完成通知及显存间数据移动，标明直连前提。
- **图 09.07 · P1 删除**　3.4 渐进式复杂度（Mermaid · graph · [L214–227](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L214-L227) · 10.84 / 4.93 px）<br>
  单一路径把部署复杂度当成绩效排序，无法解释简单负载的成本。保留条件对照表，增加何时值得测、额外消耗和可能变慢的原因。
- **图 09.08 · P2 删除**　4. 设计理念总结（Mermaid · graph · [L240–250](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/03-dynamo-design-philosophy.md#L240-L250) · 16 / 7.47 px）<br>
  各类形容词汇到“目标”，重复篇首，读者学不到新机制。结尾改用一次路由未命中的排查问题，引到系统组件与下一章运行时。

<a id="p10"></a>

### 10　一次请求穿过哪些组件

**修订稿**　[一次请求穿过哪些组件](../../content/dynamo/01-architecture-overview/04-system-architecture.md) · 1 张时序图

原审查 P1 · 正文 · 理解部署

**一次流式请求经过哪些组件，返回路径在哪里？**

- **现状**　[L8–19](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/04-system-architecture.md#L8-L19) 区分了事件与请求，[L42–49](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/04-system-architecture.md#L42-L49) 又用匿名 Operator 表示单向管道，难以对照调试。
- **改法**　用同一条请求把服务发现、选路、执行与首段写回串起来，将命名细节移至组件章节。
- **验收**　能说明已生成却未到客户端时先查哪段。　同读 [请求处理流程](#p27)

- **图 10.01 · P1 修改**　开篇 · 一次请求穿过哪些组件（Mermaid · flowchart · [L8–17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/04-system-architecture.md#L8-L17) · 11.92 / 5.42 px）<br>
  虚线暗示索引独立于推理，但请求和响应边没有载荷。给上下行分别标消息、模型输入、生成增量、SSE，虚线图例注明异步 KV 事件。
- **图 10.02 · P2 合并**　Namespace 和组件地址（Mermaid · graph · [L23–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/04-system-architecture.md#L23-L36) · 16 / 10.25 px）<br>
  生产和开发各列两名同名 worker，却没有查询条件说明隔离。并入组件命名图，使用同名端点、两个 namespace 和一次只返回生产实例的查找。
- **图 10.03 · P1 合并**　流式管道的处理方向（Mermaid · graph · [L42–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/04-system-architecture.md#L42-L47) · 16 / 7.34 px）<br>
  Operator 1、2 没有具体身份，输出流也不回到调用方。并入本页首图，用预处理、路由和响应写回替换匿名节点，保持同一请求标识。

<a id="p11"></a>

### 11　聚合、P/D 分离与部署环境

**修订稿**　[聚合、P/D 分离与部署环境](../../content/dynamo/01-architecture-overview/05-deployment-modes.md) · 1 张时间轴

原审查 P1 · 正文 · 理解部署

**单机可以分离 P/D 吗，如何比较两池与聚合？**

- **现状**　[L6–13](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/01-architecture-overview/05-deployment-modes.md#L6-L13) 声明两个独立问题，却将聚合、分离、文件发现和 Kubernetes 平列为四选一。
- **改法**　改成执行模式乘发现环境的二维表，补对齐设备总数的两条请求时间线，交接等待和纯传输分别标。
- **验收**　能组合单机分离和文件发现，并列出公平比较所需的固定项。　同读 [P/D 分离如何交接 KV](#p26)

<a id="p12"></a>

## 12　运行时层原理

**修订稿**　[运行时层原理](../../content/dynamo/02-runtime-layer/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**看不见 worker 时，应先查运行时的哪一层？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/_index.md#L5) 按术语列出内容，服务发现这一常用入口不明显。
- **改法**　加一条从名称到成员列表的文字路线，跳转组件与发现两节即可。
- **验收**　能直接找到 file 模式的验证方法。　同读 [Runtime 双层设计](#p16)

<a id="p13"></a>

### 13　运行时与服务发现导读

**修订稿**　[运行时与服务发现导读](../../content/dynamo/02-runtime-layer/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**只想解决端点找不到，是否要读完 Rust 异步基础？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/README.md#L8) 提到三种发现后端，下面目录仍把服务发现排最后。
- **改法**　分为调试优先和源码优先两条短列表，不另画图。
- **验收**　能从报错直达端点全名和实例观察。　同读 [服务发现怎样维护实例集合](#p19)

<a id="p14"></a>

### 14　Rust 异步编程基础

**修订稿**　[Rust 异步编程基础](../../content/dynamo/02-runtime-layer/01-async-programming-basics.md) · 1 张时序图

原审查 P1 · 正文 · 追踪运行时

**一次请求等网络时，谁让执行器继续推进其他请求？**

- **现状**　[L74–98](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L74-L98) 解释 poll 和唤醒，[L264–285](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L264-L285) 又把分池说成不会争 CPU，混淆任务调度与硬件隔离。
- **改法**　沿请求 A 等待、B 运行、A 再被调度组织正文，双池归属交给运行时篇。
- **验收**　能区分发出唤醒与执行器再次 poll 的两个时刻。　同读 [Runtime 双层设计](#p16)

- **图 14.01 · P2 合并**　1.1 同步 I/O 的问题（Mermaid · sequenceDiagram · [L16–25](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L16-L25) · 16 / 10.45 px）<br>
  单独一幅阻塞等待图看不出失去的执行机会。与异步例子共用 A、B 两个请求和同一时间轴，标出阻塞时 B 等待的区间。
- **图 14.02 · P1 重绘**　1.2 异步 I/O 的优势（Mermaid · graph · [L36–44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L36-L44) · 16 / 16 px）<br>
  单线程箭头串起四次动作，看不见 I/O 在后台推进。按线程和 I/O 分泳道，标 A 让出、B 开始，以及 A 就绪后等待调度的间隙。
- **图 14.03 · P2 保留**　2.2 Poll 状态机 · 一个等待 I/O 的 Future 如何再被 poll（时序 SVG · [L74–98](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L74-L98) · 5 步 · 17.92 / 13.88 px）<br>
  从挂起到再被 poll 的动作值得保留，能衔接 Future 的返回类型。沿用原参与者，在图注中对应 Pending 与 Ready 两个返回点。
- **图 14.04 · P2 修改**　3.2 状态机转换（Mermaid · stateDiagram-v2 · [L129–137](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L129-L137) · 16 / 8.75 px）<br>
  等待响应和等待 JSON 的状态只有英文代号，和前图的 poll 难以对应。用两个 await 作为节点副标题，标出挂起、恢复以及提前报错的出口。
- **图 14.05 · P2 合并**　4.1 核心组件（Mermaid · graph · [L158–185](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L158-L185) · 10.39 / 4.73 px）<br>
  嵌套组件将两种调度方式与 I/O 驱动并列，主路径被淹没。保留本例使用的调度器、就绪队列及唤醒边，把备选模式放在比较表。
- **图 14.06 · P1 重绘**　4.2 Work-Stealing 调度（Mermaid · graph · [L191–206](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L191-L206) · 16 / 10.46 px）<br>
  同一框写多个任务名，无法分辨哪些任务在执行、哪些可被窃取。画两个队列快照，将一个等待中的任务移到空闲线程，突出在运行的任务未迁移。
- **图 14.07 · P2 修改**　4.3 Blocking 线程池（Mermaid · graph · [L228–242](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L228-L242) · 16 / 7.91 px）<br>
  线程池的方框未说明异步调用方如何等到阻塞任务的结果。用一次文件读取标出提交、等待句柄、后台完成和唤醒原任务。
- **图 14.08 · P2 合并**　5.2 双运行时设计（Mermaid · graph · [L264–281](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/01-async-programming-basics.md#L264-L281) · 8.16 / 3.71 px）<br>
  与下篇双运行时图重复，缺共享 CPU 的限制。在运行时篇统一示例，本页结尾只说明阻塞任务与后台调度是不同问题。

<a id="p15"></a>

### 15　分布式系统基础

**修订稿**　[分布式系统基础](../../content/dynamo/02-runtime-layer/02-distributed-system-basics.md) · 1 张时间轴

原审查 P1 · 正文 · 追踪运行时

**为什么进程已经下线，客户端仍能选中它？**

- **现状**　[L16–48](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L16-L48) 先给产品贴一致性标签，租约、实例列表和事件滞后的因果链反而分散。
- **改法**　用一个失联实例串起注册、续租、删除和客户端观察，把 CAP 与 Actor 压成概念旁注。
- **验收**　能解释失联后到成员删除之间的可见窗口。　同读 [服务发现怎样维护实例集合](#p19)

- **图 15.01 · P1 重绘**　1.1 三个保证（Mermaid · graph · [L16–27](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L16-L27) · 14.36 / 6.53 px）<br>
  三角形只连接三个名词，读者不知道发生网络分区时读写会怎样。画两侧副本断连后的一次写入和一次读取，列出等待与返回旧值两种后果。
- **图 15.02 · P2 删除**　1.2 系统分类（Mermaid · graph · [L37–44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L37-L44) · 14.01 / 6.37 px）<br>
  孤立的 CA、CP、AP 框既缺操作也缺一致性配置。改用上图中的一次读写说明取舍，剔除与当前部署无关的产品分类。
- **图 15.03 · P2 修改**　2.1 客户端发现模式（Mermaid · sequenceDiagram · [L56–73](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L56-L73) · 12.17 / 5.53 px）<br>
  客户端查询并直连的顺序清晰，与服务端发现图的区别不突出。高亮拿到实例地址、挑选目标的两步，固定后端为 P1、P2 便于比较。
- **图 15.04 · P2 合并**　2.2 服务端发现模式（Mermaid · sequenceDiagram · [L87–103](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L87-L103) · 12.17 / 5.53 px）<br>
  重复上一图的注册和返回步骤，负载均衡器的责任变化不醒目。并排画客户端直连和经代理转发，分别圈出维护实例清单的一方。
- **图 15.05 · P1 修改**　3.2 Lease 租约机制 · 租约停止续期后发生什么（时序 SVG · [L135–159](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L135-L159) · 5 步 · 17.92 / 13.88 px）<br>
  停止续期到记录消失缺少明确时间间隔。让最后一次续租、TTL 窗口、删除事件、客户端应用更新沿同一时钟展开。
- **图 15.06 · P2 删除**　4.1 核心概念（Mermaid · graph · [L177–196](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L177-L196) · 7.54 / 3.43 px）<br>
  三个抽象 Actor 和消息边未解释 Dynamo 中哪个状态由谁维护。用一句类比引出组件端点即可，避免用邮箱推导串行处理保证。
- **图 15.07 · P1 修改**　4.3 Dynamo 中的应用（Mermaid · graph · [L210–221](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L210-L221) · 16 / 16 px）<br>
  Component、Endpoint 与邮箱的类比容易被读成固定传输或执行模型。标明仅作类比，改画 echo 的地址、两名实例及独立选择的请求通道。
- **图 15.08 · P2 合并**　5.1 强一致性 vs 最终一致性（Mermaid · graph · [L235–245](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/02-distributed-system-basics.md#L235-L245) · 8.74 / 3.97 px）<br>
  “立即看到”和“稍后看到”没有一个共同的写入点。并入分区示例，在两次查询旁给出成员版本和返回值，标出可观察的差异。

<a id="p16"></a>

### 16　Runtime 双层设计

**修订稿**　[Runtime 双层设计](../../content/dynamo/02-runtime-layer/03-runtime-design.md) · 1 张 Mermaid、1 张时序图、1 张状态图

原审查 P1 · 正文 · 追踪运行时

**本地 runtime 和分布式 runtime 各负责什么，谁来关停？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L8) 说明默认 TCP、ZMQ，[L14–52](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L14-L52) 却把 etcd 和 NATS 一起画成固定依赖。初始化、取消和退出分散在十幅图中。
- **改法**　沿 echo 进程的创建、服务、退出讲所有权，另列显式启用 etcd 或 NATS 时的差异。
- **验收**　能为 file 模式指出需要启动的组件、清理者及不涉及的租约操作。　同读 [Namespace、Component 与 Endpoint](#p17)

- **图 16.01 · P1 重绘**　1. 设计理念（Mermaid · graph · [L14–52](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L14-L52) · 6.4 / 2.91 px）<br>
  四层框把可选客户端画成共同依赖，缺默认事件通道。左侧画进程内执行器，右侧分发现、请求、事件三行，标本机示例的 file、TCP、ZMQ 和替代项。
- **图 16.02 · P2 修改**　2.2 RuntimeType 枚举（Mermaid · graph · [L90–105](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L90-L105) · 16 / 15.49 px）<br>
  两组创建与关闭动作平行展开，占用篇幅却不突出生命周期归属。将运行时来源、谁创建、谁关闭并排成两行，模式名与对应枚举逐项核实。
- **图 16.03 · P1 重绘**　2.3 Primary vs Secondary Runtime（Mermaid · graph · [L116–134](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L116-L134) · 7.18 / 3.26 px）<br>
  将业务与后台分框容易误读成物理隔离，缺共同资源。用两个线程池处理请求、续租的例子，底部画共享 CPU，标出可能竞争的部分。
- **图 16.04 · P2 合并**　3.2 类图（Mermaid · classDiagram · [L192–218](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L192-L218) · 16 / 13.23 px）<br>
  类字段在附近代码里已有，类图难以回答实例由谁持有。并入首图，只画运行时对象与句柄的持有关系，明确与跨进程网络边的区别。
- **图 16.05 · P2 修改**　3.3 初始化流程 · 启动时如何接好运行时组件（时序 SVG · [L222–242](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L222-L242) · 4 步 · 17.92 / 13.88 px）<br>
  初始化步骤未标出何时已能接收用户调用。在运行时创建之后补端点登记分界，给每一步对应一个日志或 API 返回值。
- **图 16.06 · P1 修改**　3.4 组件注册表 (Registry)（Mermaid · graph · [L248–268](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L248-L268) · 16 / 7.68 px）<br>
  注册表与多个 Service 的关系容易被外推至所有请求后端。标明适用传输配置，沿同一组件的两个端点画复用资源与各自独立的处理函数。
- **图 16.07 · P2 修改**　4.1 CancellationToken 层级（Mermaid · graph · [L284–300](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L284-L300) · 14.04 / 6.39 px）<br>
  树展示父子关系，子节点单独取消的影响范围仍须查表。用相同树形的两个小图分别取消根和 A1，未受影响的兄弟分支保持原样。
- **图 16.08 · P1 重绘**　4.2 与 etcd Lease 的绑定（Mermaid · sequenceDiagram · [L314–330](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L314-L330) · 11.8 / 5.37 px）<br>
  Revoke 后的图注写租约过期，把主动撤销和 TTL 到期混为同一条路径。分成正常关停与失联两支，在键删除处汇合，再通知观察者。
- **图 16.09 · P1 修改**　4.3 Graceful Shutdown 流程 · 关闭信号如何走到进程退出（时序 SVG · [L334–358](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L334-L358) · 5 步 · 17.92 / 13.88 px）<br>
  “排空已接请求”只有一次单向通知，读者看不出超时与正常结束的分别。并置请求完成和关闭期限两个终止点，标出停止接单、注销和退出。
- **图 16.10 · P2 修改**　5.2 配置管理（Mermaid · graph · [L389–397](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/03-runtime-design.md#L389-L397) · 8.33 / 3.79 px）<br>
  只列配置来源，缺同一个键在多处出现时的实际结果。核对固定版本的加载入口后，用一个键的两个覆盖值演示优先级与最终读值。

<a id="p17"></a>

### 17　Namespace、Component 与 Endpoint

**修订稿**　[Namespace、Component 与 Endpoint](../../content/dynamo/02-runtime-layer/04-component-system.md) · 1 张状态图

原审查 P1 · 正文 · 追踪运行时

**两个独立进程怎样找到同一个 echo 端点？**

- **现状**　[L8–13](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/04-component-system.md#L8-L13) 画出了两个实例，后文讲两个进程，初学者容易将客户端也计为服务实例。
- **改法**　用一个客户端、两个服务实例说明地址与实例 ID 的区别，复用 SDK 的完整名称并给拼错名称的对照。
- **验收**　能判断哪个字段写错会得到空成员列表。　同读 [用 Python 注册流式 endpoint](#p48)

- **图 17.01 · P2 修改**　开篇 · Namespace、Component 与 Endpoint（Mermaid · flowchart · [L8–13](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/04-component-system.md#L8-L13) · 16 / 7.62 px）<br>
  三段名称与实例的连线形状相同，难辨命名层级和动态成员。把 cookbook.echo.generate 合为一条带分段标签的地址，下面列 A、B 和 B 离场后的列表。

<a id="p18"></a>

### 18　Pipeline 架构

**修订稿**　[Pipeline 架构](../../content/dynamo/02-runtime-layer/05-pipeline-architecture.md) · 2 张时序图

原审查 P1 · 正文 · 追踪运行时

**一条输入如何变成多段响应，取消又沿哪条路径传播？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L8) 提出请求类型、流和取消，[L335–359](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L335-L359) 的回程却从处理阶段直接跳到前端写回，缺交接。
- **改法**　先给一次生成的双向调用，再按经过的阶段解释 trait 和上下文，四类流型独立成表。
- **验收**　能沿同一请求 ID 找出两项输出和取消信号的接收者。　同读 [请求处理流程](#p27)

- **图 18.01 · P2 修改**　1.2 AsyncEngine Trait（Mermaid · classDiagram · [L40–63](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L40-L63) · 16 / 10.41 px）<br>
  泛型名在类图和签名中重复，难看出一次调用返回流的原因。用具体 Req、Resp 和单项类型替换一组占位符，标出调用失败与迭代失败的位置。
- **图 18.02 · P1 修改**　1.3 AsyncEngineContext · 客户端取消时谁结束流（时序 SVG · [L69–89](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L69-L89) · 4 步 · 17.92 / 13.88 px）<br>
  客户端取消到流停止之间未区分发出取消与后端实际收尾。给同一请求标出断开、上下文收到取消、停止产出与资源释放四个观察点。
- **图 18.03 · P2 重绘**　2.1 四种 Pipeline 类型（Mermaid · graph · [L104–121](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L104-L121) · 4.22 / 1.92 px）<br>
  四组输入和输出画成多个独立方框，比较时需反复读英文。按单项或流式输入输出排成二乘二表，在一进多出格标明当前聊天例子。
- **图 18.04 · P2 合并**　3.1 基本概念（Mermaid · graph · [L155–161](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L155-L161) · 16 / 16 px）<br>
  Source、Operator、Sink 各连一次，缺数据或调用方。把三种角色标在双向主图对应端点，按去程与回程分别解释。
- **图 18.05 · P2 删除**　3.4 Edge 连接（Mermaid · graph · [L192–195](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L192-L195) · 16 / 11.55 px）<br>
  Source→Edge→Sink 仅重复连接定义，容易把边当额外处理阶段。在主图箭头旁标上传递类型，由一条边表达连接关系。
- **图 18.06 · P2 合并**　3.5 Operator Trait（Mermaid · graph · [L201–211](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L201-L211) · 16 / 10.39 px）<br>
  UpIn 等方位依赖读者先记住英文缩写。将四个端口直接放进预处理器框边，给出聊天消息、引擎输入、结果和文本增量。
- **图 18.07 · P1 重绘**　3.6 Pipeline 构建示例（Mermaid · graph · [L215–230](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L215-L230) · 7.01 / 3.19 px）<br>
  去程与回程分成两列独立节点，同一组件身份被拆散。保持前端、处理器、后端位置不变，用相反方向双行箭头展示单次请求和多次响应。
- **图 18.08 · P2 修改**　4.3 Context 传递示意（Mermaid · graph · [L271–291](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L271-L291) · 10.42 / 4.74 px）<br>
  同一 ID 出现多次，哪些字段被替换与共享不易读。固定 abc123 和控制句柄一行，只让载荷类型改变，并在下方同步累积阶段列表。
- **图 18.09 · P2 合并**　5.1 LLM 生成 Pipeline（Mermaid · graph · [L322–331](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L322-L331) · 16 / 16 px）<br>
  线性排列分词、路由和反分词，读者难以追踪响应返回哪一端。并入双向主图，在去程标分词与路由，在回程标反分词和 SSE 写回。
- **图 18.10 · P1 修改**　5.2 请求处理流程 · 同一请求的去程与回程（时序 SVG · [L335–359](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/05-pipeline-architecture.md#L335-L359) · 5 步 · 17.92 / 13.88 px）<br>
  Worker 把结果交给处理阶段，下一条却由前端直接写出。补处理阶段到前端的一跳，用两个增量演示重复路径，结尾区分正常终止与取消。

<a id="p19"></a>

### 19　服务发现怎样维护实例集合

**修订稿**　[服务发现怎样维护实例集合](../../content/dynamo/02-runtime-layer/06-service-discovery.md) · 1 张状态图

原审查 P1 · 正文 · 追踪运行时

**订阅变化时如何避免漏掉刚加入的实例？**

- **现状**　[L30–56](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/06-service-discovery.md#L30-L56) 说从快照接上变更，图中没有版本号，[L60](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/06-service-discovery.md#L60) 又换到 file 实验，容易混用两种语义。
- **改法**　以 etcd 快照和紧接的一次注册举例，将 file 实验提前作可运行起点，并标明哪些观察只适用 etcd。
- **验收**　能写出 P1、P2 加入或离场后客户端的三次候选集合。　同读 [etcd 模式下的注册与失效](#p40)

- **图 19.01 · P2 合并**　在 etcd 模式下追踪租约（Mermaid · sequenceDiagram · [L14–26](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/06-service-discovery.md#L14-L26) · 16 / 9.45 px）<br>
  只到绑定租约，10 秒还容易被理解成服务默认值。并入 etcd 专篇，标明 TTL 是示例，保留注册键与租约 ID 的对应。
- **图 19.02 · P1 修改**　客户端如何看到成员变化 · 从完整名单接上成员变更（时序 SVG · [L30–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/02-runtime-layer/06-service-discovery.md#L30-L54) · 5 步 · 17.92 / 13.88 px）<br>
  Worker 一栏同时代表 P1、P2，事件修订边界不可见。分列实例，标快照修订 r、r 后的新增与删除事件，在右侧逐行更新客户端集合。

<a id="p20"></a>

## 20　LLM 推理层原理

**修订稿**　[LLM 推理层原理](../../content/dynamo/03-llm-inference-layer/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**选中了 worker，为什么请求还会排队？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/_index.md#L5) 将引擎、worker 和分离执行放在同一层介绍，未点出两次调度。
- **改法**　用两句文字区分实例选择与引擎选批，分别链接对应章节，无需图。
- **验收**　能判断当前等待发生在前端还是引擎。　同读 [vLLM Worker 的启动、注册和执行](#p25)

<a id="p21"></a>

### 21　推理引擎与 worker 导读

**修订稿**　[推理引擎与 worker 导读](../../content/dynamo/03-llm-inference-layer/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**要跟踪一条聚合请求，应先读哪几篇？**

- **现状**　[L8–15](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/README.md#L8-L15) 的学习目标分聚合和分离，目录却只给一种顺序。
- **改法**　提供聚合主线与分离加读项，文字标出需要对照的后端版本。
- **验收**　聚合读者能跳过跨机交接而读到输出。　同读 [不同后端怎样接入同一个 Dynamo 服务](#p24)

<a id="p22"></a>

### 22　推理引擎原理

**修订稿**　[推理引擎原理](../../content/dynamo/03-llm-inference-layer/01-inference-engine-basics.md) · 1 张状态图

原审查 P0 · 正文 · 接入推理引擎

**70B 模型的一个请求需要多少 KV，决定它能否入批的是什么？**

- **现状**　[L124–149](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/01-inference-engine-basics.md#L124-L149) 将 H 标成 64，照此计算会得到本栏 8 个 KV 头算例的 8 倍。140 GB 权重在图中变为 70 GB，缺分片或量化前提。
- **改法**　统一 80 层、8 个 KV 头、维度 128、FP16 的例子，分列全模型和单卡预算，再回到 C 能否补入。
- **验收**　4096 token 全模型 KV 为 1.25 GiB，能指出每卡估算所需的并行参数。　同读 [KV Cache 原理](#p30)

- **图 22.01 · P2 重绘**　1. 推理引擎核心功能（Mermaid · graph · [L14–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/01-inference-engine-basics.md#L14-L41) · 15.36 / 6.98 px）<br>
  四组清单没有边，无法回答入口处的等待问题。按启动、每轮选批、前向、采样画主线，接入 token 预算与 KV 空间两项限制。
- **图 22.02 · P2 修改**　2.2 并行策略（Mermaid · graph · [L57–72](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/01-inference-engine-basics.md#L57-L72) · 16 / 13.12 px）<br>
  “部分权重”没说明同一层按什么切分，双向箭头含义也不清。同一两卡例子上，TP 画一层矩阵的两片和集合通信，PP 画层间激活交接。
- **图 22.03 · P1 修改**　3.2 动态批处理 (Continuous Batching) · 同一 worker 怎样补入下一条请求（状态 SVG · [L91–107](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/01-inference-engine-basics.md#L91-L107) · 3 步 · 17.91 / 15.11 px）<br>
  A 一退出 C 就入批，缺少文首强调的资源条件。在执行槽下增加可分配块与本轮预算，补一格空槽存在但 C 暂不能进入的情况。
- **图 22.04 · P1 重绘**　4.3 GPU HBM 容量限制（Mermaid · graph · [L144–154](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/01-inference-engine-basics.md#L144-L154) · 16 / 12.44 px）<br>
  图中 70 GB 权重未注明分片方式，与 10 GB KV 相加后也没交代激活空间。声明单卡分片假设，先扣权重、激活及运行时预留，余量才作为 KV 上限。
- **图 22.05 · P1 修改**　5.1 算子融合（Mermaid · graph · [L164–178](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/01-inference-engine-basics.md#L164-L178) · 16 / 9.3 px）<br>
  正文说合为一个 kernel，图里融合投影与融合注意力仍是两步。为两种融合分别画调用边界，标哪些中间结果还需读写，避免将两者混算。
- **图 22.06 · P2 合并**　6.2 采样流程（Mermaid · graph · [L203–210](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/01-inference-engine-basics.md#L203-L210) · 9.76 / 4.44 px）<br>
  固定温度、Top-K、Top-P 顺序的通用图在请求处理篇再次出现。此处改用一次小词表采样的数值表，显式说明选用的过滤器和参数。

<a id="p23"></a>

### 23　vLLM 技术解析

**修订稿**　[vLLM 技术解析](../../content/dynamo/03-llm-inference-layer/02-vllm-internals.md) · 2 张状态图

原审查 P0 · 正文 · 接入推理引擎

**vLLM 0.31.0 抢占后如何恢复，三条请求共享前缀能省几块？**

- **现状**　[L68–82](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/02-vllm-internals.md#L68-L82) 图算出 12 块减至 6 块，文写约 60%。[L88–143](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/02-vllm-internals.md#L88-L143) 将重算也送进 CPU 交换队列，与指定版本 V1 实现冲突。
- **改法**　对照 [v0.31.0 抢占实现](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/core/sched/scheduler.py#L1538-L1580)，写明释放块、已算 token 数清零、置为 PREEMPTED 后回 waiting。
- **验收**　能复算节省 50%，并沿 _preempt_request 找到重新入队位置。　同读 vLLM · [调度器怎样安排一轮 token](03-vllm.md#p18)

- **图 23.01 · P2 重绘**　1.1 传统方法的问题（Mermaid · graph · [L16–25](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/02-vllm-internals.md#L16-L25) · 16 / 15.16 px）<br>
  多个请求与碎片各占独立方框，看不出空闲区是否连续。在同一地址条上画两个不足的新空洞和一个更大的申请，给出总空闲及最大连续区间。
- **图 23.02 · P1 重绘**　1.2 PagedAttention 设计（Mermaid · graph · [L36–55](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/02-vllm-internals.md#L36-L55) · 5.84 / 2.65 px）<br>
  三行逻辑编号经一个页表框指向一串物理号，无法查出任一 token 的位置。给每个请求独立块表，追踪一个逻辑块到设备槽，并与共享例共用编号。
- **图 23.03 · P0 修改**　1.4 块共享示例（Mermaid · graph · [L68–80](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/02-vllm-internals.md#L68-L80) · 16 / 10.36 px）<br>
  共享三块、私有各一块的结构成立，但正文节省比例与图不符。左右并排未共享的 3×4 和共享的 3+3，标出各块引用数与节省 6/12。
- **图 23.04 · P0 重绘**　2.1 三队列架构（Mermaid · graph · [L92–105](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/02-vllm-internals.md#L92-L105) · 16 / 11.02 px）<br>
  内存不足必进 Swapped 的边与文中指定 V1 版本不符。按 [V1 调度器](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/core/sched/scheduler.py#L1555-L1580)画 running 退出、释放块、PREEMPTED、回 waiting，分清状态名和队列名。
- **图 23.05 · P0 合并**　2.3 调度策略（Mermaid · sequenceDiagram · [L117–136](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/02-vllm-internals.md#L117-L136) · 9.85 / 4.48 px）<br>
  把 Swap 和 Recompute 都画到被定义为已卸载的同一队列，读者会错查 CPU 数据。并入抢占状态图，用一次 KV 块不足标出计数归零和后续重新调度。
- **图 23.06 · P1 修改**　3.1 迭代级调度 · 一轮结束后谁可以进入下一批（时序 SVG · [L153–173](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/02-vllm-internals.md#L153-L173) · 4 步 · 17.92 / 13.88 px）<br>
  等待请求自行进入批次的箭头隐藏了谁作决定。由引擎调度器检查预算，再把 B、C 送入下一轮，突出外部路由只参与最初选实例。

<a id="p24"></a>

### 24　不同后端怎样接入同一个 Dynamo 服务

**修订稿**　[不同后端怎样接入同一个 Dynamo 服务](../../content/dynamo/03-llm-inference-layer/03-multi-engine-abstraction.md) · 1 张时序图

原审查 P1 · 正文 · 接入推理引擎

**相同聊天请求换后端后，哪些信息不能直接照搬？**

- **现状**　[L26–34](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/03-multi-engine-abstraction.md#L26-L34) 声称比较三处表示，却没有给出任何实际载荷，读者只能记住后端名称。
- **改法**　沿一条消息展示前端文本、路由所需输入及 worker 本地执行参数，再分列三种后端的交接描述和版本。
- **验收**　能指出 vLLM 远端块描述与 SGLang bootstrap 分别交给谁。　同读 [vLLM Worker 的启动、注册和执行](#p25)

- **图 24.01 · P1 修改**　先核对镜像，再选择示例（Mermaid · flowchart · [L16–22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/03-multi-engine-abstraction.md#L16-L22) · 16 / 7.32 px）<br>
  前端同时射向三个后端，容易被误读成一次请求广播。给三条边标为可选部署，仅高亮本次模型注册且被选中的一个 worker，画回程。

<a id="p25"></a>

### 25　vLLM Worker 的启动、注册和执行

**修订稿**　[vLLM Worker 的启动、注册和执行](../../content/dynamo/03-llm-inference-layer/04-worker-design.md) · 1 张时序图

原审查 P1 · 正文 · 接入推理引擎

**worker 日志显示加载完成，但模型列表为空，要查哪里？**

- **现状**　[L10–15](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/04-worker-design.md#L10-L15) 列了入口，[L45–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/04-worker-design.md#L45-L47) 只说查日志，缺能把引擎就绪与端点发布分开的证据。
- **改法**　把启动表加上实际观察命令或日志字段，标明普通和 headless 路径，用单机启动篇的模型做检查。
- **验收**　能区分引擎未初始化、未注册和能发现但生成失败。　同读 [在本机启动 Dynamo frontend 和 worker](#p50)

- **图 25.01 · P2 修改**　顺着 worker 入口读一遍启动路径 · vLLM worker 何时出现在模型列表（时序 SVG · [L17–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/04-worker-design.md#L17-L41) · 5 步 · 17.92 / 13.88 px）<br>
  模型列表可见与首次调用成功各占一步，但最后只有转发箭头。在注册、发现、返回文本处标出对应探针，补 worker 返回首项到前端的一跳。

<a id="p26"></a>

### 26　P/D 分离如何交接 KV

**修订稿**　[P/D 分离如何交接 KV](../../content/dynamo/03-llm-inference-layer/05-disaggregated-serving.md) · 1 张时间轴

原审查 P1 · 正文 · 接入推理引擎

**P 已结束，D 为什么还不能生成，下一条请求能并行吗？**

- **现状**　[L8–10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/05-disaggregated-serving.md#L8-L10) 讲两种后端时序，[L14–34](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/05-disaggregated-serving.md#L14-L34) 却只在三行移动 A、B，无法区分收到描述、开始复制和可读。
- **改法**　以 vLLM 双 GPU 为主例，把脚本角色对应到四个时间点，SGLang 另注差异，链接 NIXL 交接。
- **验收**　能指出 B 的预填充与 A 的传输或解码各自重叠在哪一段。　同读 [P/D 分离中的 NIXL 传输](#p42)

- **图 26.01 · P1 重绘**　两个池各自可以推进哪些工作 · P 计算 B 时，D 可以生成 A（状态 SVG · [L14–34](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/05-disaggregated-serving.md#L14-L34) · 4 步 · 17.91 / 15.11 px）<br>
  单列状态板无法比较两个请求持续多久或 D 等了多久。按 P、连接器、D 三行画共享时间轴，区分 A 的描述到达与数据就绪，标 B 的后续排队。

<a id="p27"></a>

### 27　请求处理流程

**修订稿**　[请求处理流程](../../content/dynamo/03-llm-inference-layer/06-request-processing.md) · 1 张 Mermaid、1 张时序图、1 张状态图

原审查 P1 · 正文 · 接入推理引擎

**模型已经输出 ID，为什么客户端还没有收到可见文字？**

- **现状**　[L71–91](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/06-request-processing.md#L71-L91) 假定一项就能解成完整词，[L224–261](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/06-request-processing.md#L224-L261) 将内部输出、停止条件和 SSE 挤在一幅图，容易误解为逐 token 一一对应。
- **改法**　用同一请求从模板、选路跟到增量解码，加入暂时无可显示文本和最终停止的例子，协议细节转 HTTP 篇。
- **验收**　拼接全部可见增量能还原文本，能解释首个网络事件可能没有内容。　同读 [OpenAI 兼容 API](#p55)

- **图 27.01 · P2 合并**　1. 处理流程概览（Mermaid · graph · [L12–25](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/06-request-processing.md#L12-L25) · 6.09 / 2.77 px）<br>
  主链把 KV 感知路由固定为一个步骤，与后面的完整流程重复。保留一张带可选路由标识的首段请求图，注明后端与部署方式。
- **图 27.02 · P1 修改**　2.3 增量解码流程 · 增量解码只发新增文字（时序 SVG · [L71–91](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/06-request-processing.md#L71-L91) · 4 步 · 17.92 / 13.88 px）<br>
  Hello 和 world 的边界恰好可独立显示，未展示缓冲作用。加一个尚不能组成完整字符的中间状态，分别写累计文本、已发边界和本次实际发送内容。
- **图 27.03 · P1 重绘**　3.1 处理流程（Mermaid · flowchart · [L99–109](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/06-request-processing.md#L99-L109) · 8.06 / 3.66 px）<br>
  采样与停止条件接在分词后面，看起来由 token 序列依次推导。把消息渲染与请求参数提取画成并行的数据来源，在 BackendInput 汇合。
- **图 27.04 · P2 删除**　4.2 采样流程（Mermaid · graph · [L162–169](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/06-request-processing.md#L162-L169) · 10.89 / 4.95 px）<br>
  重复引擎篇的采样顺序，没有说明 HTTP 字段怎样进入后端。改列请求字段、解析结果和适用后端，引用同一组小词表数值。
- **图 27.05 · P1 重绘**　6. 完整请求处理流程（Mermaid · sequenceDiagram · [L224–261](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/03-llm-inference-layer/06-request-processing.md#L224-L261) · 6.7 / 3.05 px）<br>
  七方长图中 Decoder 没回传结果，内部结束和客户端终止事件分界不明。按首个输出前后拆两段，画解码结果回流、finish_reason 和前端发送终止事件。

<a id="p28"></a>

## 28　KV Cache 管理与路由

**修订稿**　[KV Cache 管理与路由](../../content/dynamo/04-kv-cache-system/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**索引能不能直接给引擎返回 KV？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/_index.md#L5) 将索引与多层存储并列，未点明存放的数据不同。
- **改法**　文字分出位置估计、真实块与加载三个入口，指向本章实例即可。
- **验收**　知道要查位置还是查传输完成。　同读 [如何从两名 worker 中选择 KV 路由目标](#p32)

<a id="p29"></a>

### 29　KV 缓存与路由导读

**修订稿**　[KV 缓存与路由导读](../../content/dynamo/04-kv-cache-system/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**从一次预估命中到真实复用要读哪几篇？**

- **现状**　[L8–15](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/README.md#L8-L15) 按篇名排序，索引更新的前因放在选择结果之后。
- **改法**　加一行事件→索引→选择→实际加载的跳转顺序，不重复绘图。
- **验收**　能循序追到估计与事实分叉的位置。　同读 [KV 块管理器与路由索引的职责](#p34)

<a id="p30"></a>

### 30　KV Cache 原理

**修订稿**　[KV Cache 原理](../../content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md) · 1 张状态图、1 张时间轴

原审查 P0 · 正文 · 理解缓存路由

**GQA 中每 token 保存多少字节，随长度如何增长？**

- **现状**　[L123–150](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L123-L150) 将 H 定义成注意力头数，代入时却使用 8 个 KV 头。[L155–170](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L155-L170) 的线性载荷画成先平后升，16K 对应的值也偏高。
- **改法**　统一 H_kv 定义，区分有效载荷、页尾占用与物理预留。把多头基础移至前文，给出可复算表。
- **验收**　本例每 token 327680 B，4096 和 16384 个位置分别占 1.25 与 5 GiB。　同读 vLLM · [KV Cache 概念](03-vllm.md#p12)

- **图 30.01 · P1 修改**　1.1 Q/K/V 计算（文本示意 · [L22–30](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L22-L30)）<br>
  Q、K、V 同写三维形状，没交代是单头示意还是全模型。显式标单层，补查询头和 KV 头两个维度，框出跨步保存的 K、V。
- **图 30.02 · P2 合并**　1.2 Attention Score 计算（Mermaid · graph · [L42–52](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L42-L52) · 8.6 / 3.91 px）<br>
  将掩码一律标成可选，缺当前生成场景下什么位置可见。接入入门篇的因果矩阵，区分完整提示和单个末位查询可访问的列。
- **图 30.03 · P2 删除**　1.3 Multi-Head Attention（文本示意 · [L58–68](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L58-L68)）<br>
  逐头复制公式和拼接过程，仍不能说明 GQA 为何只存八组。在下篇共享 KV 头对照中解释，把本节缩成一句形状说明。
- **图 30.04 · P2 修改**　2.1 自回归生成的计算冗余（文本示意 · [L78–83](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L78-L83)）<br>
  用自然语言词界代替 token 边界，示意长度无法直接带入后文。改成已知的两枚输入 ID 和一枚新 ID，按位置标旧 KV 读取与新增写入。
- **图 30.05 · P1 修改**　2.2 复杂度分析（Mermaid · sequenceDiagram · [L97–113](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L97-L113) · 15.3 / 6.96 px）<br>
  用户中途再发“继续生成”，容易误读成每步都需要一次外部请求。保留一次用户输入，在模型内部循环画 How 被送回及缓存长度增加，输出沿原连接返回。
- **图 30.06 · P0 重绘**　3.3 内存增长曲线（文本示意 · [L155–170](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L155-L170)）<br>
  图中前段一直约 1 GB，后段斜率突变，横坐标每次翻倍却等距，与本页给定公式不符。用真实 token 数等比例横轴，从原点连至 4096 对 1.25 GiB 和 16384 对 5 GiB。
- **图 30.07 · P2 重绘**　4.1 逻辑视图（Mermaid · graph · [L178–194](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L178-L194) · 14.15 / 6.43 px）<br>
  相同形状字符串重复六次，层、头、序列三个维度很难比较。放大一层一组 K 和 V，标出 8 头、128 维和增长方向，再用层数乘 80。
- **图 30.08 · P1 重绘**　4.2 物理布局（文本示意 · [L200–213](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L200-L213)）<br>
  请求各占一整段 HBM，容易当成分页实现的实际连续布局。外层保留显存预算，内层展开带编号的离散 KV 槽和共享块引用，注明示意布局。
- **图 30.09 · P2 合并**　5.1 Prefill 阶段（Mermaid · graph · [L223–230](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L223-L230) · 16 / 16 px）<br>
  预填充产生首个 token 后结束，未说明该 token 是否已有 KV。接下幅图画 n 个提示位置已写入，首个采样结果作为下一步输入。
- **图 30.10 · P1 修改**　5.2 Decode 阶段（Mermaid · graph · [L241–250](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L241-L250) · 16 / 9.82 px）<br>
  历史读取和追加都指向注意力，缺当前查询 Q 以及新旧长度。标 Q 的一行对 n+1 列 K、V，区分本轮读取的历史和本轮形成的新值。
- **图 30.11 · P2 删除**　6.1 KV Cache 管理的挑战（Mermaid · graph · [L275–290](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/01-transformer-kv-cache.md#L275-L290) · 16 / 10.02 px）<br>
  内存碎片、传输延迟等宽泛词组无法对应后续可查的数据。用三行问题索引，分别链接分页、路由估计和卸载回填及其观测量。

<a id="p31"></a>

### 31　优化技术综述

**修订稿**　[优化技术综述](../../content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md) · 1 张状态图、1 张时间轴

原审查 P0 · 正文 · 理解缓存路由

**能省内存、少算提示和降低 TTFT 的机制有何不同？**

- **现状**　[L339](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L339) 把选择规则简化为最高命中，[1.6.2 路由说明](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/kv-aware-routing.md)还计入在途负载。[L349–354](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L349-L354) 给出吞吐 5 倍等结果却无环境、负载或对应实验。
- **改法**　按本地、路由、跨层复制重组。将未经溯源的比例撤下，用同一组块演算各项收益和额外成本。
- **验收**　能举出命中高但总等待更久的例子，并分别计算少用的块与少算的位置。　同读 [如何从两名 worker 中选择 KV 路由目标](#p32)

- **图 31.01 · P2 重绘**　1. 优化技术全景（Mermaid · graph · [L12–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L12-L32) · 12.32 / 5.6 px）<br>
  技术清单没有说明各方法改变了什么量。用引擎、路由器、存储三个责任区分别连接占用块数、待算位置和读回字节。
- **图 31.02 · P1 重绘**　2.1 传统连续内存的问题（文本示意 · [L42–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L42-L54)）<br>
  预留但未使用的位置和请求间的空洞混称碎片。统一地址刻度区分已使用、已保留、空闲三种区域，加入一次释放再申请。
- **图 31.03 · P2 修改**　2.2 PagedAttention 核心思想（文本示意 · [L60–71](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L60-L71)）<br>
  八块映射可以手算，但没有物理槽编号，下一图又改用别的编号。为每格添加 0 至 7 的物理编号，保留 S1 的 0、1、6 供后图继续查。
- **图 31.04 · P1 合并**　2.3 块表（Block Table）（Mermaid · graph · [L75–98](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L75-L98) · 13.03 / 5.92 px）<br>
  上图 S1 从 0、1、6 跳成 5、12、3，读者无法逐块复核。并入八槽布局，使用每块 64 个位置，让 token 128 沿第三项抵达物理块 6。
- **图 31.05 · P2 修改**　3.1 前缀复用场景（文本示意 · [L117–123](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L117-L123)）<br>
  文字下划线靠字符宽度对齐，无法表达分词后完整块的边界。将共同提示与各自问题分列，另给一行示例 token ID 和完整块截止位置。
- **图 31.06 · P2 合并**　3.2 Prefix Caching 机制（Mermaid · graph · [L127–142](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L127-L142) · 16 / 8.43 px）<br>
  前面讲两个问题，这里突然有三个请求，且没有完整页约束。沿用两个请求，前缀画成被双重引用的整块，末尾不足一块的部分单独标注。
- **图 31.07 · P2 合并**　4.1 Multi-Query Attention (MQA)（文本示意 · [L169–177](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L169-L177)）<br>
  重复写四次同名 K、V 容易误读为四份存储。并入三种注意力对照，让四个 Q 实际指向同一对 K、V。
- **图 31.08 · P2 合并**　4.2 Grouped-Query Attention (GQA)（文本示意 · [L183–191](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L183-L191)）<br>
  图例画四头分两组，文字骤然换成 64 到 8，比例不连续。在共用图下先算 4 到 2，再说明 64 个 Q 每 8 个共享一组的实际模型。
- **图 31.09 · P1 修改**　4.3 三种注意力对比（Mermaid · graph · [L195–217](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L195-L217) · 16 / 8.53 px）<br>
  横向三组只连接 K，不能直接读出 K 与 V 合计存多少。统一四个查询位置，对应 4、2、1 对 KV，附相同形状下的相对字节数。
- **图 31.10 · P1 重绘**　5.1 分层存储架构（文本示意 · [L236–256](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L236-L256)）<br>
  存储层内带宽和跨层通道带宽放在一列，难用来估算回填时间。容量写入节点，带宽标到有方向的复制边，并为示例给出设备、消息大小和单位。
- **图 31.11 · P1 修改**　5.2 Offloading 策略（Mermaid · graph · [L260–276](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L260-L276) · 16 / 15.16 px）<br>
  85% 等条件无来源，看起来像 Dynamo 默认触发阈值。将教学假设与实际配置分开，按触发、候选淘汰、复制完成、源端释放标四步。
- **图 31.12 · P1 重绘**　5.3 预取机制 · 一份主机 KV 如何提前回到设备（时序 SVG · [L282–302](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L282-L302) · 4 步 · 17.92 / 13.88 px）<br>
  只列查找和复制顺序，无法知道预取提前了多少时间。画有无预取两条同尺度时间线，标复制发起、模型需要 K、真正可读和剩余等待。
- **图 31.13 · P1 删除**　6.1 技术整合（Mermaid · graph · [L312–331](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/02-kv-optimization-survey.md#L312-L331) · 11.68 / 5.31 px）<br>
  每项技术直接指向高吞吐或低 TTFT，跳过负载和复制代价。以本页责任区图为主，结尾用可复算的受益条件表替代固定效果箭头。

<a id="p32"></a>

### 32　如何从两名 worker 中选择 KV 路由目标

**修订稿**　[如何从两名 worker 中选择 KV 路由目标](../../content/dynamo/04-kv-cache-system/03-kv-aware-router.md) · 1 张时序图、1 张独立 SVG

原审查 P1 · 正文 · 理解缓存路由

**P1 多命中两块，什么情况下仍该考虑 P2？**

- **现状**　[L10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/03-kv-aware-router.md#L10) 提出排队反例，[L41–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/03-kv-aware-router.md#L41-L43) 的可复算例只算 4 和 6 块，未演示选择反转。
- **改法**　给每块相同的假设耗时，再让 P1 多等三块耗时，单列教学估算与真实评分实现的差别。
- **验收**　能指出排队差超过两块计算时间时，简化模型中 P2 更快。　同读 [KV 事件如何更新路由视图](#p35)

- **图 32.01 · P1 重绘**　开篇 · 如何从两名 worker 中选择 KV 路由目标 · 相同负载下，前缀命中如何影响路由（独立 SVG · [L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/03-kv-aware-router.md#L8) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/dynamo-route.svg) · 3 步 · 23.79 / 12.04 px）<br>
  SVG 只画同负载下选 P1，最后跳到 Decode，未展示最难理解的权衡。固定六块输入，并列两条队列和剩余计算条，第二帧只增加 P1 等待并标出选择反转。
- **图 32.02 · P1 修改**　路由一次需要哪些输入（Mermaid · sequenceDiagram · [L16–37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/03-kv-aware-router.md#L16-L37) · 9.6 / 4.37 px）<br>
  客户端拿 worker_id 再直发，容易与外部 HTTP 客户端混淆。明确发起者是内部调用方，在返回边附两个候选的重叠量及负载，声明示意或核对源码。

<a id="p33"></a>

### 33　路由索引怎样表达共享前缀

**修订稿**　[路由索引怎样表达共享前缀](../../content/dynamo/04-kv-cache-system/04-radix-tree-indexing.md) · 1 张独立 SVG

原审查 P1 · 正文 · 理解缓存路由

**多个实例共享一个前缀，查到分叉时各算几块？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/04-radix-tree-indexing.md#L6) 用 A、B、D，[L18–31](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/04-radix-tree-indexing.md#L18-L31) 改成字符串，[L44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/04-radix-tree-indexing.md#L44) 又回到块。读者难以把压缩边和计数对应起来。
- **改法**　统一使用 ABC、AX 两条已存路径，展示压缩前后、边内部分命中和某实例移除。
- **验收**　查询 ABD 得到 P1 两块、P2 一块，移除 P1 后仍保留 P2 的 A。　同读 [KV 块管理器与路由索引的职责](#p34)

- **图 33.01 · P2 合并**　Trie 与 Radix Tree（文本示意 · [L18–23](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/04-radix-tree-indexing.md#L18-L23)）<br>
  字符树引入 test 等新材料，斜线对齐也依赖等宽字体。用块序列 ABC、AX 并排画未压缩与压缩树，保留同一份成员标记。
- **图 33.02 · P1 合并**　Trie 与 Radix Tree（文本示意 · [L27–31](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/04-radix-tree-indexing.md#L27-L31)）<br>
  压缩树只示范字符串合并，未说明查询在长边中途失配。合并进查找图，把 B、C 放进一条边，让查询在匹配 B 后遇 D 停止。
- **图 33.03 · P1 修改**　对包含分叉的请求进行查找 · 从索引树查 A、B、D（独立 SVG · [L44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/04-radix-tree-indexing.md#L44) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/dynamo-prefix-members.svg) · 4 步 · 22.78 / 11.53 px）<br>
  每步计数值得保留，但 SVG 称为压缩树却把无分叉的 B、C 逐块展开。标明逐块示意或增加压缩对照，在尾帧擦除 P1，观察 A 的 P2 成员仍在。

<a id="p34"></a>

### 34　KV 块管理器与路由索引的职责

**修订稿**　[KV 块管理器与路由索引的职责](../../content/dynamo/04-kv-cache-system/05-kv-cache-manager.md) · 1 张状态图

原审查 P1 · 正文 · 理解缓存路由

**一份 KV 被两个请求共享，谁结束后空间才可回收？**

- **现状**　[L14–18](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/05-kv-cache-manager.md#L14-L18) 将释放引用与容量回升联系，[L31](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/05-kv-cache-manager.md#L31) 又说最后释放后仍可能命中，缺可回收与已重用的区分。
- **改法**　补分步状态图，跟踪两个强引用、一个弱引用、缓存驻留和实际覆盖，分开显示主机与设备副本。
- **验收**　能解释强引用归零后为何仍可能升级成功，覆盖后为何要重新查找。　同读 [KV 事件如何更新路由视图](#p35)

<a id="p35"></a>

### 35　KV 事件如何更新路由视图

**修订稿**　[KV 事件如何更新路由视图](../../content/dynamo/04-kv-cache-system/06-kv-event-system.md) · 1 张状态图

原审查 P1 · 正文 · 理解缓存路由

**路由器估计命中 32 个 token，为什么引擎只复用 16 个？**

- **现状**　[L14–38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/06-kv-event-system.md#L14-L38) 图示查询后才驱逐，缺实际执行那一刻，[L42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/06-kv-event-system.md#L42) 的反例没有算到执行结果。
- **改法**　沿 96-token 输入排列查索引、驱逐、执行与事件送达，标出三处各自持有的状态。
- **验收**　能算出预计剩 64 个、实际剩 80 个输入位置，注明按整块简化。　同读 [如何从两名 worker 中选择 KV 路由目标](#p32)

- **图 35.01 · P1 重绘**　创建与驱逐之间的一次查询 · 两个事件之间的一次路由查询（时序 SVG · [L14–38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/04-kv-cache-system/06-kv-event-system.md#L14-L38) · 5 步 · 17.92 / 13.88 px）<br>
  查询只出现答案，缺请求到达 P1 时的检查，无法看出估计失效。同步显示索引和本地块表，插入删除事件尚在途时的执行，标出 2 块与 1 块的差异。

<a id="p36"></a>

## 36　分布式通信机制

**修订稿**　[分布式通信机制](../../content/dynamo/05-distributed-communication/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**请求能生成却看不到缓存事件，该看哪条通道？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/_index.md#L5) 提到三个平面和 KV，但缺从故障到主题的索引。
- **改法**　补四行流量与排障入口表，避免再画组件总图。
- **验收**　能直接跳到事件订阅或数据传输两节。　同读 [发现、请求与事件三个通信平面](#p39)

<a id="p37"></a>

### 37　分布式通信与数据传输导读

**修订稿**　[分布式通信与数据传输导读](../../content/dynamo/05-distributed-communication/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**单机使用文件发现，哪些通信篇可以跳过？**

- **现状**　[L8–15](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/README.md#L8-L15) 默认 TCP 和 ZMQ 与可选 etcd、NATS 在目录中平列。
- **改法**　注明默认路径、选择特定后端时加读项及 P/D 专用篇，文字足够。
- **验收**　能按自己的启动参数挑出相关章节。　同读 [通信基础](#p38)

<a id="p38"></a>

### 38　通信基础

**修订稿**　[通信基础](../../content/dynamo/05-distributed-communication/01-distributed-comm-basics.md) · 1 张时序图、1 张状态图

原审查 P1 · 正文 · 通信进阶

**发现、请求、事件和 KV 字节各走哪条通道？**

- **现状**　[L142–147](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L142-L147) 将消息队列笼统写成持久可靠，[L198–207](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L198-L207) 给固定延迟与吞吐却缺硬件和负载。通用知识压过 Dynamo 的例子。
- **改法**　提前 L255 的实际部署关系，按消息类型引出模式，删除无依据的性能比较，CAP 链回运行时篇。
- **验收**　能说明 RPC 正常时事件仍可能落后，给出检查入口。　同读 [发现、请求与事件三个通信平面](#p39)

- **图 38.01 · P2 修改**　1.1 通信模式对比（文本示意 · [L14–26](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L14-L26)）<br>
  宽字符表把一对多、阻塞方式与消息模式混成互斥分类。改为 Markdown 表，分调用关系、等待方式、用途三列，使用同一组服务实例。
- **图 38.02 · P1 修改**　1.2 请求-响应模式（Mermaid · sequenceDiagram · [L30–44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L30-L44) · 16 / 10.45 px）<br>
  异步回边标 Callback/Future，看起来由服务器把本地等待对象传回来。两条回边都标响应，客户端内部画挂起、恢复和可继续的其他任务。
- **图 38.03 · P2 修改**　1.3 发布-订阅模式（Mermaid · graph · [L48–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L48-L57) · 15.04 / 6.84 px）<br>
  发布者和订阅者只有编号，没说明传的是什么。用 P1 报告新增块 A，两个路由索引各自接收同一事件，标订阅建立的前提。
- **图 38.04 · P2 合并**　2.1 为什么需要服务发现（Mermaid · graph · [L77–94](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L77-L94) · 16 / 7.48 px）<br>
  与分布式系统基础的两张发现图重复，未提供新的部署细节。引用前章，当前页只在总图上标服务地址由谁查询。
- **图 38.05 · P2 修改**　3.1 消息队列的作用 · 生产和消费短时不同速（状态 SVG · [L118–138](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L118-L138) · 4 步 · 17.91 / 15.11 px）<br>
  队列刚满就切到继续消费，缺少容量限制下生产者的行为。给两个槽加容量说明，把 A 在处理、B/C 等待和下一项能否写入分开表示。
- **图 38.06 · P2 合并**　3.3 消息模式（文本示意 · [L152–154](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L152-L154)）<br>
  只有一个消费者，无法体现多个消费者竞争同一消息。与发布订阅并排，两个接收者同时在线，追踪同一条消息交给谁。
- **图 38.07 · P2 合并**　3.3 消息模式（文本示意 · [L157–161](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L157-L161)）<br>
  缩进模拟分叉，窄屏不易分辨每名订阅者是否分别收到消息。并入事件图，以相同消息 ID 在两个订阅端各出现一次作对照。
- **图 38.08 · P1 重绘**　4.1 传统 TCP 的瓶颈（文本示意 · [L169–177](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L169-L177)）<br>
  两条边都写 copy，未区分 CPU 拷贝与设备 DMA，且只到本地网卡。明确展示一种常见 socket 路径，标出本地应用、内核、网卡与远端接收的职责。
- **图 38.09 · P1 合并**　4.2 RDMA 零拷贝（文本示意 · [L186–194](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L186-L194)）<br>
  只画本地缓冲区到 NIC，未解释远端地址和完成条件。与 TCP 路径共用起点和终点，增加已注册目标内存、提交控制边和完成通知。
- **图 38.10 · P2 删除**　5.1 CAP 定理（Mermaid · graph · [L221–239](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L221-L239) · 16 / 8.11 px）<br>
  重复前章 CAP 三角，不能帮助选择这次请求的通信后端。回链成员失联示例，用一行说明发现视图滞后会影响谁。
- **图 38.11 · P1 修改**　三类运行时流量（Mermaid · flowchart · [L255–262](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/01-distributed-comm-basics.md#L255-L262) · 11.25 / 5.12 px）<br>
  注册、RPC 和事件有去向，缺客户端取得地址及响应的回边。在两端之间按载荷分三行，另用独立粗箭头表示可选 P/D 数据复制。

<a id="p39"></a>

### 39　发现、请求与事件三个通信平面

**修订稿**　[发现、请求与事件三个通信平面](../../content/dynamo/05-distributed-communication/02-three-plane-architecture.md) · 1 张时序图

原审查 P1 · 正文 · 通信进阶

**为什么能正常生成，路由却反复选到无缓存实例？**

- **现状**　[L18–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/02-three-plane-architecture.md#L18-L46) 将注册、事件和本次请求排成连续六步，容易把异步事件当作每条 RPC 的前置条件。
- **改法**　引入一次事件延迟的对照，列可关联的实例 ID、块键与请求 ID，分别指向发现、订阅和转发检查。
- **验收**　能解释一次事件晚到如何影响选路而不阻止 RPC。　同读 [TCP 请求通道与 KV 传输](#p43)

- **图 39.01 · P1 重绘**　如何跟踪一个请求穿过三个平面 · 注册、事件与 RPC 各传什么（时序 SVG · [L18–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/02-three-plane-architecture.md#L18-L46) · 6 步 · 17.92 / 13.88 px）<br>
  图中只有事件先到的顺序，且路由器未回传选中实例。分开画独立事件流与请求流，补选择结果，第二种情况让事件在转发后到达。

<a id="p40"></a>

### 40　etcd 模式下的注册与失效

**修订稿**　[etcd 模式下的注册与失效](../../content/dynamo/05-distributed-communication/03-etcd-integration.md) · 1 张状态图

原审查 P1 · 正文 · 通信进阶

**worker 突然退出后，客户端何时才停止选择它？**

- **现状**　[L25](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/03-etcd-integration.md#L25) 把 t0 设为退出、t1 设为最后续租，标号逆时间，且缺服务端删除键的时刻。
- **改法**　按最后续租、失联、租约删除、观察者更新顺序整理，与主动退出并列，指导记录各时间来源。
- **验收**　能区分剩余 TTL 和观察者收到更新的延迟。　同读 [服务发现怎样维护实例集合](#p19)

- **图 40.01 · P1 修改**　租约如何从创建走向失效（Mermaid · stateDiagram-v2 · [L12–21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/03-etcd-integration.md#L12-L21) · 16 / 13.36 px）<br>
  过期到触发取消只有单边，未说失联进程是否仍能接收回调。分开存活进程主动撤销和失联后服务端过期，标清观察者在哪一步移除实例。

<a id="p41"></a>

### 41　NATS 与可选通信平面

**修订稿**　[NATS 与可选通信平面](../../content/dynamo/05-distributed-communication/04-nats-integration.md) · 1 张状态图

原审查 P1 · 正文 · 通信进阶

**只改事件后端为 NATS，断连会影响本次生成吗？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/04-nats-integration.md#L8) 提供了有用的混合部署，[L12–38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/04-nats-integration.md#L12-L38) 却切成泛化功能表，“消费者组”含义及实际订阅语义不清。
- **改法**　围绕 TCP 请求和 NATS 事件，区分普通订阅、队列组和保留重放所需条件，核对本版真实配置。
- **验收**　能说明重连后应查事件保留还是重新构建缓存视图。　同读 [KV 事件如何更新路由视图](#p35)

- **图 41.01 · P1 重绘**　事件发布订阅和持久化的区别（Mermaid · graph · [L12–28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/04-nats-integration.md#L12-L28) · 16 / 7.62 px）<br>
  两组发布订阅拓扑没有时间维度，存储方框无法说明错过的事件能否取回。同一事件在订阅离线时发出，分两行展示即时发布与配置保留后重放的结果。

<a id="p42"></a>

### 42　P/D 分离中的 NIXL 传输

**修订稿**　[P/D 分离中的 NIXL 传输](../../content/dynamo/05-distributed-communication/05-nixl-data-transfer.md) · 1 张独立 SVG

原审查 P1 · 正文 · 通信进阶

**D 收到 P 的块号，为什么仍要等待？**

- **现状**　[L12–23](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/05-nixl-data-transfer.md#L12-L23) 罗列配置和估算方法，未把两对槽位、实际传输量和等待点串成一次可核对的交接。
- **改法**　沿图中 7、9 到 2、4 的两块举例，给出每块字节假设，将事件发布、交接描述和完成信号分别对应到观察位置。
- **验收**　能算出示例搬运字节数并指出 D 首次可安全读取的时刻。　同读 [P/D 分离如何交接 KV](#p26)

- **图 42.01 · P1 修改**　一次交接经过哪些状态 · 两份地址空间中的一次 KV 交接（独立 SVG · [L10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/05-nixl-data-transfer.md#L10) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/dynamo-transfer-ready.svg) · 4 步 · 22.78 / 11.53 px）<br>
  已有控制和数据两层，写入中却丢失目标槽号，尾帧只写源端状态。固定 7→2、9→4 两行映射，独立标描述已到、复制中、D 可读和源端待释放。

<a id="p43"></a>

### 43　TCP 请求通道与 KV 传输

**修订稿**　[TCP 请求通道与 KV 传输](../../content/dynamo/05-distributed-communication/06-tcp-pipeline.md) · 1 张时序图

原审查 P1 · 正文 · 通信进阶

**HTTP 已连上，怎样确认卡在内部 RPC 还是 KV 交接？**

- **现状**　[L6–8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/06-tcp-pipeline.md#L6-L8) 提到三种不同的 tcp 地址用途，[L38–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/06-tcp-pipeline.md#L38-L42) 又只说查看连接，缺按角色识别它们的实际线索。
- **改法**　用一次聊天的前端地址、发现记录中的请求地址及事件地址作示例，标出何时转查 NIXL。
- **验收**　能指出连接建立、收到第一项和外部流结束的差别。　同读 [发现、请求与事件三个通信平面](#p39)

- **图 43.01 · P2 修改**　HTTP 流与组件间的 RPC · 内部 TCP 流如何写回 HTTP（时序 SVG · [L12–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/05-distributed-communication/06-tcp-pipeline.md#L12-L36) · 5 步 · 17.92 / 13.88 px）<br>
  内部流结束后图就停止，没有给客户端写回终止事件。补前端到客户端的最后一跳，将首个内部结果、首段可见文本和结束事件分别标出。

<a id="p44"></a>

## 44　Python SDK 原理

**修订稿**　[Python SDK 原理](../../content/dynamo/06-python-sdk/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**装好 Python 包后如何验证两个进程能互相调用？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/_index.md#L5) 强调 PyO3，未显示无需模型权重的练习入口。
- **改法**　用一句话链接 CPU 回显，把编译绑定列为选读，无需图。
- **验收**　能直接找到安装命令和双终端示例。　同读 [用 Python 注册流式 endpoint](#p48)

<a id="p45"></a>

### 45　Python 运行时与端点导读

**修订稿**　[Python 运行时与端点导读](../../content/dynamo/06-python-sdk/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**只调用现成 SDK，需要先了解绑定编译吗？**

- **现状**　[L8–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/README.md#L8-L14) 源码分析在回显之前，任务与先决条件不够明确。
- **改法**　用短清单区分调用、调试和构建三种目标，链接单机模型启动作延伸。
- **验收**　能先运行示例再回查 generate 的返回类型。　同读 [Python 客户端、端点与服务生命周期](#p49)

<a id="p46"></a>

### 46　Rust-Python 互操作

**修订稿**　[Rust-Python 互操作](../../content/dynamo/06-python-sdk/01-rust-python-interop.md) · 1 张时序图

原审查 P1 · 正文 · 调用 SDK

**Python 等一条 Rust 流时，谁唤醒下一次读取？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L8) 从回显开场，[L367](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L367) 又使用省略构造参数和另一套 namespace 调用，后半穿插打包，读者无法连续运行。
- **改法**　沿已验证的 echo 输入、等待、迭代、取消讲绑定，通用 FFI 和构建改成独立选读，明确演示代码与实际 API。
- **验收**　能从 Python 一次 await 追到 Rust 等待，再指出循环何时结束。　同读 [PyO3 绑定实现](#p47)

- **图 46.01 · P2 重绘**　1.1 Dynamo 的技术选型（Mermaid · graph · [L23–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L23-L54) · 16 / 13.4 px）<br>
  技术选型图铺开大量类名，找不到一项数据跨越边界的入口。按进程内 Python、PyO3 和 Rust 三列标 echo 的请求值、等待对象和输出项。
- **图 46.02 · P2 删除**　1.2 分层设计优势（文本示意 · [L58–78](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L58-L78)）<br>
  ASCII 分层重述上图，“用户友好”“性能优化”没有可验证的读法。把调用者与运行时各自负责的对象写进前图图注。
- **图 46.03 · P2 合并**　2.1 Foreign Function Interface（Mermaid · graph · [L88–108](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L88-L108) · 10.54 / 4.79 px）<br>
  语言 A、B 经 ABI 转换的泛化流程没有对应到 Python 对象。用一条字符串转换作前图局部放大，标转换位置与错误返回方式。
- **图 46.04 · P2 修改**　3.1 PyO3 简介（Mermaid · graph · [L150–177](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L150-L177) · 12.49 / 5.68 px）<br>
  宏、GIL 和异步等功能并置，读者难把宏和 Python 侧产物对应。只保留一个 Rust 类型、一个方法以及 Python 看到的名称和签名。
- **图 46.05 · P2 合并**　4.1 什么是 GIL（Mermaid · graph · [L254–267](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L254-L267) · 13.06 / 5.94 px）<br>
  三线程争锁的静态图不显示持锁时间，和下面管理流程割裂。并入持锁示例，用两条线程轨道标 Python 对象访问与可并行的本地工作。
- **图 46.06 · P1 重绘**　4.3 GIL 管理最佳实践（Mermaid · flowchart · [L291–307](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L291-L307) · 16 / 16 px）<br>
  “不需要 Python 对象”就走释放分支，容易被理解成所有 Rust 运算都自动解除锁。标明适用的解释器和绑定版本，沿实际示例显示显式释放与重新进入的范围。
- **图 46.07 · P1 修改**　5.1 Rust Future 与 Python Coroutine（Mermaid · graph · [L322–342](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L322-L342) · 11.24 / 5.11 px）<br>
  Tokio 和 Python 两侧对象有连线，等待和唤醒方向不明显。按提交、让出、结果就绪、恢复 await 编号，另标异常如何传回 Python。
- **图 46.08 · P2 合并**　6.1 Maturin 简介（Mermaid · graph · [L422–445](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L422-L445) · 14.7 / 6.68 px）<br>
  构建输入与输出散布在另一幅构建时序图附近，重复介绍工具。合并为源文件、构建动作、可安装产物三列，并移到选读部分。
- **图 46.09 · P2 修改**　6.4 构建流程（Mermaid · sequenceDiagram · [L476–489](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/01-rust-python-interop.md#L476-L489) · 12.17 / 5.53 px）<br>
  只展示开发环境安装顺序，未标清与构建发布 wheel 的目标差异。并列本地开发和构建产物两条命令，各给一个成功验证步骤。

<a id="p47"></a>

### 47　PyO3 绑定实现

**修订稿**　[PyO3 绑定实现](../../content/dynamo/06-python-sdk/02-pyo3-bindings.md) · 1 张时序图

原审查 P0 · 正文 · 调用 SDK

**client.generate 要先 await 吗，怎么读出一项内容？**

- **现状**　[L540](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L540) 写 item.data()，[L556–558](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L556-L558) 却直接迭代 client.generate 并取 .text，与 [L596](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L596) 的异步定义及下篇实测客户端相冲突。
- **改法**　对齐 [1.6.2 存根](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/src/dynamo/_core.pyi#L392-L401)与[回显客户端](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/examples/custom_backend/hello_world/client.py#L37-L42)。
- **验收**　照抄示例可先 await 取流，再逐项调用 data() 得到 cookbook。　同读 [用 Python 注册流式 endpoint](#p48)

- **图 47.01 · P2 保留**　1.1 Python 包结构（文本示意 · [L14–21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L14-L21)）<br>
  静态目录树适合区分类型存根和二进制扩展，不需要动画。保留相邻文件标注，说明如何在已安装环境核实模块位置及平台后缀。
- **图 47.02 · P2 修改**　1.2 绑定层架构（Mermaid · graph · [L25–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L25-L54) · 5.62 / 2.56 px）<br>
  多层模块图与目录树覆盖相近信息，缺可操作的反查路径。突出从 Python Client.generate 到存根与 Rust 绑定函数的一条线，其他类移至索引。
- **图 47.03 · P1 重绘**　2.5 调用链示意（Mermaid · sequenceDiagram · [L199–222](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L199-L222) · 7.4 / 3.36 px）<br>
  多次 await 取得 namespace 和 component，和相邻实验的 runtime.endpoint 路径不同。按 [1.6.2 端点接口](https://github.com/ai-dynamo/dynamo/blob/v1.6.2/lib/bindings/python/src/dynamo/_core.pyi#L89-L98)重画，区分同步创建、异步取 client 与等实例。
- **图 47.04 · P2 修改**　3.4 Client 方法对比（Mermaid · graph · [L310–327](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L310-L327) · 9.96 / 4.53 px）<br>
  三种方法与行为并列，难判断谁决定目标、哪种返回值需拆包。改成方法、调用者提供的信息、选择者和返回形状四列表，逐项核固定版存根。
- **图 47.05 · P1 修改**　5.2 流式响应流程 · Python 异步循环如何消费 Rust 流（时序 SVG · [L525–549](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L525-L549) · 5 步 · 17.92 / 13.88 px）<br>
  图注使用 item.data()，邻近代码改读 .text，且缺取流动作。把 await generate、异步取下一项、调用 data()、结束分成四步，与可运行示例严格一致。
- **图 47.06 · P2 删除**　6.2 类型存根的作用（Mermaid · graph · [L627–642](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/02-pyo3-bindings.md#L627-L642) · 16 / 12.25 px）<br>
  IDE 自动补全和类型检查图过于通用，没解释本页发生的误用。改用一对正确与漏 await 的代码，说明静态提示及实际运行差异。

<a id="p48"></a>

### 48　用 Python 注册流式 endpoint

**修订稿**　[用 Python 注册流式 endpoint](../../content/dynamo/06-python-sdk/03-service-decorators.md) · 1 张时序图

原审查 P1 · 正文 · 调用 SDK

**两个终端如何验证端点注册和流式回显？**

- **现状**　[L30](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/03-service-decorators.md#L30) 提示用下一节客户端，[L37–61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/03-service-decorators.md#L37-L61) 已给同名文件，下一篇换了输入和超时。单项返回也难看出流的特点。
- **改法**　保留本页唯一基线，按终端编号排命令，加双进程时序图及可选两次 yield 对照，标明实测范围。
- **验收**　基线返回 cookbook，改错端点名后停在等实例阶段。　同读 [Python 客户端、端点与服务生命周期](#p49)

<a id="p49"></a>

### 49　Python 客户端、端点与服务生命周期

**修订稿**　[Python 客户端、端点与服务生命周期](../../content/dynamo/06-python-sdk/04-dynamo-service-class.md) · 1 张时序图

原审查 P1 · 正文 · 调用 SDK

**服务启动慢、地址拼错、处理函数失败，表现有何不同？**

- **现状**　[L8–33](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/04-dynamo-service-class.md#L8-L33) 用同名 echo_client.py 重复前篇，将 18 秒换为 20 秒和 hello，标题中的关闭与释放没有演示。
- **改法**　复用前页文件，仅列故障条件与观察结果，补注册、等待、迭代和退出的生命周期图。
- **验收**　能按 wait_for_instances、generate、读取下一项定位失败阶段。　同读 [Namespace、Component 与 Endpoint](#p17)

<a id="p50"></a>

### 50　在本机启动 Dynamo frontend 和 worker

**修订稿**　[在本机启动 Dynamo frontend 和 worker](../../content/dynamo/06-python-sdk/05-cli-tools.md) · 正文与表格

原审查 P1 · 正文 · 调用 SDK

**如何证明前端已经能调到正确模型？**

- **现状**　[L12–44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/05-cli-tools.md#L12-L44) 给出三终端命令，[L50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/06-python-sdk/05-cli-tools.md#L50) 才提示健康为 200 仍可没有实例，且后文 HTTP 例子改用 8080。
- **改法**　按主机与容器位置分列命令，给注册前后健康、模型列表、真实响应各一条判据，端口表便足够。
- **验收**　能用映射的 8000 端口查到 Qwen 模型，并区分存活与能生成。　同读 [vLLM Worker 的启动、注册和执行](#p25)

<a id="p51"></a>

## 51　HTTP API 层原理

**修订稿**　[HTTP API 层原理](../../content/dynamo/07-http-api-layer/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**如何从一次 HTTP 调用逐步读到服务实现？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/_index.md#L5) 只概括兼容 API 与动态模型管理，缺客户端路径。
- **改法**　增加文字入口，按发请求、看响应、查错误串联，服务源码单列。
- **验收**　能跳过 Rust 实现找到流式调用。　同读 [OpenAI 兼容 API](#p55)

<a id="p52"></a>

### 52　HTTP 接口与流式响应导读

**修订稿**　[HTTP 接口与流式响应导读](../../content/dynamo/07-http-api-layer/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**连接中断和模型不存在应看同一篇吗？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/README.md#L8) 区分健康、输出与中断，列表只重复文章标题。
- **改法**　按无模型、首段前失败、已收到部分输出三种症状列链接，表格即可。
- **验收**　能从部分输出直达取消和流内错误段落。　同读 [REST API 基础](#p53)

<a id="p53"></a>

### 53　REST API 基础

**修订稿**　[REST API 基础](../../content/dynamo/07-http-api-layer/01-rest-api-basics.md) · 1 张状态图

原审查 P1 · 正文 · 接入 HTTP 服务

**用同一服务怎么比较普通回复与流式回复？**

- **现状**　[L335–369](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/01-rest-api-basics.md#L335-L369) 例子改用 8080，与 SDK 单机实验映射的 8000 不同。[L119–146](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/01-rest-api-basics.md#L119-L146) 将自动重连列作通用优势，未说明客户端条件。
- **改法**　沿用上一章主机地址与模型列表，先给一对只改 stream 的请求，再解释事件边界和客户端选择。
- **验收**　能识别一次完整 JSON、多个 SSE 事件及结束标志。　同读 [OpenAI 兼容 API](#p55)

- **图 53.01 · P2 删除**　1.2 HTTP 方法语义（Mermaid · graph · [L25–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/01-rest-api-basics.md#L25-L40) · 16 / 11.67 px）<br>
  GET、POST、PUT、DELETE 语义泛讲与实际演示端点重复。用模型列表和聊天生成的两行端点表，补方法、必填数据与响应格式。
- **图 53.02 · P2 合并**　2.1 流式响应需求（文本示意 · [L58–61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/01-rest-api-basics.md#L58-L61)）<br>
  一次请求一条回复的字符图与下面的对照动画信息重叠。放到相同 A、B 生成过程上，只在 B 后标一次完整响应。
- **图 53.03 · P1 合并**　2.1 流式响应需求（文本示意 · [L65–72](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/01-rest-api-basics.md#L65-L72)）<br>
  每次箭头恰好一个 token，易误解网络事件与模型步一一对应。统一改称文本增量，示范一个事件无文本以及后续可见内容。
- **图 53.04 · P1 重绘**　2.2 时序对比 · 一次请求两种返回方式（时序 SVG · [L76–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/01-rest-api-basics.md#L76-L100) · 5 步 · 17.92 / 13.88 px）<br>
  流式分支缺引擎生成步骤，A、B 还挤在一条回边。将两种响应上下对齐，沿同一生成进度分别标 A 到达、B 到达、非流式 AB 到达。
- **图 53.05 · P1 删除**　3.2 为什么选择 SSE（Mermaid · graph · [L126–146](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/01-rest-api-basics.md#L126-L146) · 12.59 / 5.72 px）<br>
  “自动重连”被画成生成服务的普遍能力，未区分浏览器事件源与 POST 读取。以客户端能力表说明请求方法、断开处理及是否有可恢复协议。
- **图 53.06 · P1 重绘**　5.3 参数效果（Mermaid · graph · [L282–295](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/01-rest-api-basics.md#L282-L295) · 16 / 9.72 px）<br>
  温度 0 指向总是相同，2 指向创意，均超出采样参数能保证的范围。固定三个 logits，在两档正温度下展示概率分布，另注贪婪选择的条件。

<a id="p54"></a>

### 54　HTTP Server 设计

**修订稿**　[HTTP Server 设计](../../content/dynamo/07-http-api-layer/02-http-server-design.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 接入 HTTP 服务

**HTTP 服务启动后，模型什么时候可用，关闭时旧请求怎样结束？**

- **现状**　[L521–525](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L521-L525) 把 Rust 示例挂到 frontend/main.py，[L80](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L80)、[L104](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L104) 和启动篇的端口也缺来源说明，难辨示意和实际入口。
- **改法**　沿进程启动、模型注册、接单、排空组织，把 Python 入口与 Rust 服务实现分开链接，标出配置覆盖值。
- **验收**　能解释注册前健康返回 200 与排空时仍有回复两种现象。　同读 [请求处理流程](#p27)

- **图 54.01 · P2 修改**　1.1 架构图（Mermaid · graph · [L14–45](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L14-L45) · 6.64 / 3.02 px）<br>
  服务、路由、处理器和引擎层都展开，关键请求容易迷失。高亮一次 chat 路径和模型查询节点，将非核心端点收为一组。
- **图 54.02 · P2 修改**　2.3 构建流程（Mermaid · sequenceDiagram · [L96–123](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L96-L123) · 11.39 / 5.18 px）<br>
  构建阶段显示 8080，前面字段默认值写 8787，单机教程使用 8000。区分构造器示例覆盖和 CLI 实际配置，在监听节点标清采用值与来源。
- **图 54.03 · P2 重绘**　3.3 状态结构图（Mermaid · classDiagram · [L215–243](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L215-L243) · 15.13 / 6.88 px）<br>
  字段和锁类型占满类图，未说明一次注册改变哪个读者的视图。用注册前后两个 ModelManager 快照，标模型列表和聊天请求分别读取的映射。
- **图 54.04 · P2 合并**　5.1 路由结构（Mermaid · graph · [L377–401](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L377-L401) · 10.64 / 4.84 px）<br>
  路由树重复总览中的 HTTP 路径，仍缺各端点可验证的事实。并入首图，余下端点用方法、处理器、可观察结果索引。
- **图 54.05 · P2 保留**　6.3 优雅关闭 · Frontend 如何排空一个已接受的请求（时序 SVG · [L487–511](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L487-L511) · 5 步 · 17.92 / 13.88 px）<br>
  用 R7 将停止接单与排空在途请求分开，适合保留。图注注明示例走正常结束，补一句期限先到时不能据此推断 R7 完成。
- **图 54.06 · P1 修改**　7.2 模型发现流程（Mermaid · sequenceDiagram · [L545–567](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/02-http-server-design.md#L545-L567) · 11.69 / 5.31 px）<br>
  删除单个 worker 就移除整个模型，未标这是最后一个实例的假设。标明 etcd 示意及实例数量，画两实例逐个下线并核对最终移除模型的条件。

<a id="p55"></a>

### 55　OpenAI 兼容 API

**修订稿**　[OpenAI 兼容 API](../../content/dynamo/07-http-api-layer/03-openai-compatible-api.md) · 1 张时序图

原审查 P1 · 正文 · 接入 HTTP 服务

**同一个聊天调用有哪些通用字段，哪些依赖 Dynamo 或后端？**

- **现状**　[L307–332](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/03-openai-compatible-api.md#L307-L332) 列扩展选项但缺实际支持验证，[L468–492](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/03-openai-compatible-api.md#L468-L492) 把内部处理方式写成所有路径都成立。
- **改法**　先演示单机模型的最小请求，分列通用和扩展字段，再沿同一响应展示增量及聚合，注明已核对的版本与处理器。
- **验收**　能从 message 或 delta 取文本，知道如何验证某个扩展是否生效。　同读 [流式响应处理](#p56)

- **图 55.01 · P2 修改**　2.2 处理流程 · 一个 chat completion 的必要字段（时序 SVG · [L130–154](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/03-openai-compatible-api.md#L130-L154) · 5 步 · 17.92 / 13.88 px）<br>
  标题说必要字段，图上多为“构造输入”“执行生成”等动作。将 model、messages 和 choices 中实际读取的路径标到边上，附最小输入和返回片段。
- **图 55.02 · P1 重绘**　6.1 设计原因（Mermaid · graph · [L474–492](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/03-openai-compatible-api.md#L474-L492) · 14.3 / 6.5 px）<br>
  共用一个“始终流式生成”节点，无法看出分支在哪里被选择。用相同的 A、B 两项在前端分支，展示逐项 SSE 写出与等待结束后组合 JSON。

<a id="p56"></a>

### 56　流式响应处理

**修订稿**　[流式响应处理](../../content/dynamo/07-http-api-layer/04-streaming-response.md) · 2 张状态图

原审查 P0 · 正文 · 接入 HTTP 服务

**浏览器如何用 POST 读取生成流，如何识别正常结束和断线？**

- **现状**　[L424–432](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/04-streaming-response.md#L424-L432) 给原生 EventSource 传 method、headers 和 body，[HTML 标准](https://html.spec.whatwg.org/multipage/server-sent-events.html#the-eventsource-interface)的构造选项只含 withCredentials，无法发出示例要求的聊天请求。
- **改法**　改用 fetch POST 读取响应流，演示跨分块保留半个事件、解析空增量与终止标记，再展示主动取消。
- **验收**　在浏览器确认请求方法和 JSON 体，跨两次读取的事件能正确还原，取消后停止消费。　同读 [错误处理](#p57)

- **图 56.01 · P2 修改**　2.3 转换流程（Mermaid · graph · [L103–125](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/04-streaming-response.md#L103-L125) · 14.39 / 6.54 px）<br>
  转换步骤主要是内部类型名，无法看到最终线上格式。用一条真实或明确标为示意的增量，逐列对应注解、序列化内容、事件分隔和客户端读值。
- **图 56.02 · P1 修改**　3.3 断开处理流程（Mermaid · flowchart · [L182–199](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/04-streaming-response.md#L182-L199) · 16 / 9.82 px）<br>
  连接存活判断和发送成功被画成同一种即时可见状态。分别画写出失败、检测到断开和正常结束，标出取消何时传给上游。
- **图 56.03 · P1 合并**　5.1 完整管道（Mermaid · graph · [L262–293](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/04-streaming-response.md#L262-L293) · 5.01 / 2.28 px）<br>
  完整管道与事件转换图重复，缺用户端拆包这一关键环节。用一条端到端图，放大同一 SSE 事件跨两个网络读取片段时的缓存与拼接。
- **图 56.04 · P1 修改**　7.2 背压处理 · 慢客户端如何让有界队列填满（状态 SVG · [L388–408](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/04-streaming-response.md#L388-L408) · 4 步 · 17.91 / 15.11 px）<br>
  读 A 后 B、C 已占满两槽，状态却又标可写，易误解还有空间。插入 B 独占、C 待写的中间帧，写入 C 后标已满，区分前文容量 8 与示例 2。

<a id="p57"></a>

### 57　错误处理

**修订稿**　[错误处理](../../content/dynamo/07-http-api-layer/05-error-handling.md) · 1 张时序图

原审查 P1 · 正文 · 接入 HTTP 服务

**已收到部分回复后发生错误，客户端和监控分别会看到什么？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/05-error-handling.md#L8) 区分流内错误，[L175–192](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/05-error-handling.md#L175-L192) 却将所有错误汇入 JSON。[L359](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/05-error-handling.md#L359) 的在途数例子也没覆盖中途断开。
- **改法**　按响应头发出前、发出后和客户端取消分组，将同一请求的返回、终止原因与指标变化对应起来。
- **验收**　能解释 HTTP 200 为何无法证明整条生成成功，确认每条结束路径只结算一次。　同读 [流式响应处理](#p56)

- **图 57.01 · P1 重绘**　3.2 错误流程图（Mermaid · flowchart · [L175–192](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/05-error-handling.md#L175-L192) · 9.13 / 4.15 px）<br>
  所有出口都是状态码加 JSON，遗漏已开始发送的 SSE。第一处分支判断是否已写响应头，再按错误类型或流中终止分流，标明客户端可见证据。
- **图 57.02 · P1 修改**　6.4 RAII 流程 · 在途数怎样回到零（时序 SVG · [L359–379](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/dynamo/07-http-api-layer/05-error-handling.md#L359-L379) · 4 步 · 17.92 / 13.88 px）<br>
  守卫释放只有一个结局，成功、异常和调用方放弃没有对照。用一个在途计数器展示三条互斥结束路径都从 1 回到 0，另标各自的结束状态。
