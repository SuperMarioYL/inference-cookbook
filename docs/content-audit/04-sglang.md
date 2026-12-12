# SGLang 文章与配图审查

[返回修订总览](README.md) · 修订 41 页，含原 P0 5 页 · 现有 5 张 Mermaid、39 张 SVG，共 148 个 SVG 步骤。

用两次共享手册的请求跟踪进程消息、前缀树、排队与增量文本。基础例子应在分布式配置之前读通。以正文 0.5.23 为基线，涉及不同调用形态时，先核对文内类型和示例，未复跑设备后端。

**初读顺序**　[从一份共享文档理解 SGLang](#p06) → [用 SGLang 0.5.23 启动文本服务](#p07) → [跟踪一次流式生成](#p10) → [KV Cache 基础](#p16) → [RadixAttention 如何复用共同前缀](#p17)

**深入阅读**　[TokenizerManager](#p11) → [Scheduler 怎样选择下一批请求](#p12) → [ModelRunner](#p14) → [Detokenizer](#p13) → [性能分析](#p40)

**本栏目录**　[栏目入口](#p01) · [扬帆起航](#p03) · [入门篇](#p05) · [核心架构篇](#p09) · [内存与缓存篇](#p15) · [批处理与调度篇](#p20) · [性能优化篇](#p25) · [分布式与并行篇](#p30) · [高级特性篇](#p34) · [实战调试篇](#p38)

**原 P0 对照**　[TokenizerManager](#p11) · [Detokenizer](#p13) · [内存池管理](#p18) · [多模态](#p37) · [性能分析](#p40)

以下记录保留修订前的标题、问题与原图编号，供逐项核对。每页的“修订稿”链接打开当前正文，行号和图源回到审查时的提交。字号是旧图在桌面和手机正文栏的估算中位数，单位为 px。原图合并、改画或改成表格后不再沿用旧编号。参见[复核方法](README.md#checks)。

<a id="p01"></a>

## 01　SGLang

**修订稿**　[SGLang](../../content/sglang/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**第一次跑通服务后怎样验证共享前缀？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/_index.md#L8) 要求发两条相似请求，却没有说明怎样判断命中。
- **改法**　仅用两步文字给出固定输入和核对 device_prefix_len 的入口，把章节目录交给 README。
- **验收**　能找到第二条请求的匹配记录。　同读 [从一份共享文档理解 SGLang](#p06)

<a id="p02"></a>

### 02　SGLang 0.5.23 章节目录

**修订稿**　[SGLang 0.5.23 章节目录](../../content/sglang/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**已知某个问题，怎样直达对应教程？**

- **现状**　[L8–61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/README.md#L8-L61) 路线和全量目录并存，与阅读指南部分重复，后半按技术名排列。
- **改法**　保留完整章节表，给各组加一个可回答的问题，入口建议链接指南，无需图。
- **验收**　根据“有空位仍在等”能找到准入与调度章节。　同读 [SGLang 0.5.23 阅读指南](#p04)

<a id="p03"></a>

## 03　扬帆起航

**修订稿**　[SGLang 0.5.23 阅读起点](../../content/sglang/00-overview/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**本文档采用哪一版 SGLang？**

- **现状**　[L2–7](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/00-overview/_index.md#L2-L7) 只有泛称和排序，侧栏不显示学习任务。
- **改法**　标题写清阅读指南与 0.5.23，直接指向唯一子页，用文字即可。
- **验收**　从侧栏可定位版本说明。　同读 [SGLang 0.5.23 阅读指南](#p04)

<a id="p04"></a>

### 04　SGLang 0.5.23 阅读指南

**修订稿**　[SGLang 0.5.23 阅读指南](../../content/sglang/00-overview/overview.md) · 正文与表格

原审查 P2 · 导读 · 选读与导航

**要观察一次请求的完整路径，先准备什么？**

- **现状**　[L9–17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/00-overview/overview.md#L9-L17) 列出五个问题，记录硬件、参数和后端的要求放在最后，读者容易跳过。
- **改法**　把启动环境、请求 ID 和匹配长度做成三行准备表，链接各篇观察点。
- **验收**　能选出运行、定位进程和查缓存的最短路线。　同读 [用 SGLang 0.5.23 启动文本服务](#p07)

<a id="p05"></a>

## 05　入门篇

**修订稿**　[入门篇](../../content/sglang/01-getting-started/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**单卡入门做到哪一步算成功？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/_index.md#L5) 只列概述、安装和架构，未说明后端分支。
- **改法**　文字串起环境选择、模型列表、首个响应、进程定位，分列 CUDA 与 MLX。
- **验收**　知道到哪篇确认模型处于可用状态。　同读 [从一份共享文档理解 SGLang](#p06)

<a id="p06"></a>

### 06　从一份共享文档理解 SGLang

**修订稿**　[从一份共享文档理解 SGLang](../../content/sglang/01-getting-started/01-introduction.md) · 1 张状态图

原审查 P1 · 正文 · 初次运行

**同一份文档放在不同会话标识之后还能复用多少？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/01-introduction.md#L6) 的共享文档在 [L40–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/01-introduction.md#L40-L57) 换成英文对话，图上笼统承诺显存下降，初学者难判断实际可复用范围。
- **改法**　贯穿两份相同文档和不同问题，再前置不同标识作反例，连接 Radix 的 token 演算。
- **验收**　能标出第一处分叉，说明可匹配长度和实际命中的区别。　同读 [RadixAttention 如何复用共同前缀](#p17)

- **图 06.01 · P2 重绘**　推理服务面对哪几种压力（Mermaid · graph · [L14–34](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/01-introduction.md#L14-L34) · 5.46 / 2.48 px）<br>
  挑战名词树没有连接文档、两次请求和可观察量。同一对请求画首次预填充、第二次可跳过部分与各自解码，圈出首个输出和后续间隔。
- **图 06.02 · P1 重绘**　什么时候能共用一个系统提示（Mermaid · graph · [L40–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/01-introduction.md#L40-L57) · 8.47 / 3.85 px）<br>
  树节点用英文片段，图旁三个优势框没有命中条件。用 [11,12,13,14] 和 [11,12,21,22] 共用前两项，另画前置不同 ID 后从根分叉。

<a id="p07"></a>

### 07　用 SGLang 0.5.23 启动文本服务

**修订稿**　[用 SGLang 0.5.23 启动文本服务](../../content/sglang/01-getting-started/02-quick-start.md) · 正文与表格

原审查 P1 · 正文 · 初次运行

**在本机选哪条启动路径，怎样确认返回的是目标模型？**

- **现状**　[L19–24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/02-quick-start.md#L19-L24)、84–139 的三类调用各用不同输入，MLX 启动参数又未与后续示例逐一对应。
- **改法**　按环境分栏明确已验证组合，给同一问题的聊天、原生和离线返回字段表，不必强加架构图。
- **验收**　能核对模型名和非空响应，解释聊天模板造成的输入差异。　同读 [跟踪一次流式生成](#p10)

<a id="p08"></a>

### 08　SGLang 文本服务的进程和状态

**修订稿**　[SGLang 文本服务的进程和状态](../../content/sglang/01-getting-started/03-architecture-overview.md) · 1 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 初次运行

**一个 R7 请求从哪个进程出发，又由谁交回客户端？**

- **现状**　[L8–17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/03-architecture-overview.md#L8-L17) 把进程、对象和 HTTP 混列，[L60–83](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/03-architecture-overview.md#L60-L83) 分开画了前端和设备，却未区分初始化与逐批执行。
- **改法**　先固定单机普通文本服务，沿 R7 标边界、消息和谁持有等待状态，下一篇跟增量。
- **验收**　能按顺序说出三类消息及各自发送方。　同读 [跟踪一次流式生成](#p10)

- **图 08.01 · P1 重绘**　开篇 · SGLang 文本服务的进程和状态（Mermaid · flowchart · [L8–17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/03-architecture-overview.md#L8-L17) · 11.88 / 5.4 px）<br>
  HTTP、TM、调度和 Worker 画成同类节点，读者容易按框数统计进程。按给定部署划分进程框，框内画调用，跨框标 IPC 消息类型，回到同一条 HTTP 流。
- **图 08.02 · P2 修改**　ZeroMQ 通信 · R7 如何穿过三个进程（时序 SVG · [L27–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/03-architecture-overview.md#L27-L47) · 4 步 · 17.92 / 13.88 px）<br>
  三次交接和自唤醒顺序清晰，表中的消息名未落在箭头上。在每条箭头上写消息名和 rid，回程带上同批 R8，最后仅唤醒有增量的连接。
- **图 08.03 · P2 合并**　前端处理与设备批次（Mermaid · graph · [L60–71](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/03-architecture-overview.md#L60-L71) · 9.43 / 4.29 px）<br>
  单线“等待结果”看不出异步等待是否阻塞其他请求。并入 R7 轨迹，用第二条 R8 的输入与回复展示一个连接等待时另一个可以推进。
- **图 08.04 · P1 修改**　前端处理与设备批次（Mermaid · graph · [L73–83](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/01-getting-started/03-architecture-overview.md#L73-L83) · 16 / 16 px）<br>
  将加载模型和每批准备顺次连接，像每次请求都要重新加载。上方独立列一次性权重加载，下方只画准备、前向和采样循环，连回调度器。

<a id="p09"></a>

## 09　核心架构篇

**修订稿**　[核心架构篇](../../content/sglang/02-core-architecture/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**分词、调度、反分词各持有哪些状态？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/_index.md#L5) 列了五个专名，没有进入或返回方向。
- **改法**　按去程、设备、回程给出消息与章节对照表，沿用 R7。
- **验收**　能从“已出 ID 未见文本”定位回程章节。　同读 [SGLang 文本服务的进程和状态](#p08)

<a id="p10"></a>

### 10　跟踪一次流式生成

**修订稿**　[跟踪一次流式生成](../../content/sglang/02-core-architecture/04-request-lifecycle.md) · 2 张时序图

原审查 P1 · 正文 · 追踪请求

**第一批 token 已产生，为什么用户还没收到字？**

- **现状**　[L17–37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/04-request-lifecycle.md#L17-L37) 标题说到运行批次，图停在分词管理器。[L69–76](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/04-request-lifecycle.md#L69-L76) 第二批缺反分词回传。
- **改法**　以一条带 stream 参数的请求对照完整 SSE 示例，记录首个 ID、可见文本与结束事件，链接反分词篇。
- **验收**　可从两次设备输出还原同一连接上的增量。　同读 [Detokenizer](#p13)

- **图 10.01 · P1 重绘**　从分词结果到运行批次（Mermaid · graph · [L19–37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/04-request-lifecycle.md#L19-L37) · 6.54 / 2.98 px）<br>
  从接收到响应全在 TM 内，表中 Req、ScheduleBatch 和 ForwardBatch 没有落点。沿 R7 标输入对象变化，画入队、查前缀、拼入批次和 worker 接手四个边界。
- **图 10.02 · P1 修改**　客户端如何收到文本 · 两次增量如何回到连接（时序 SVG · [L53–77](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/04-request-lifecycle.md#L53-L77) · 5 步 · 17.92 / 13.88 px）<br>
  第二批 ID 抵达反分词器后直接跳到前端发结尾，中间少一次文本交接。补回 BatchStrOut 和第二个文本事件，单独画 finish_reason 及流结束标记。

<a id="p11"></a>

### 11　TokenizerManager

**修订稿**　[TokenizerManager](../../content/sglang/02-core-architecture/05-tokenizer-manager.md) · 1 张时序图、1 张状态图

原审查 P0 · 正文 · 追踪请求

**前端怎样只唤醒 R8，取消 R7 时又清理什么？**

- **现状**　[L219](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L219) 直接把列表作 dataclass 字段默认值，定义类就会报错。[L685–695](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L685-L695) 发出取消后即清理本地状态，图上却先画远端回收。
- **改法**　先沿 rid 展示登记、等待、唤醒、清理，改用独立列表工厂，分开异步取消与远端回收。
- **验收**　两个请求的输出列表独立，R7 断开后 R8 能继续返回。　同读 [跟踪一次流式生成](#p10)

- **图 11.01 · P1 重绘**　TokenizerManager 职责（Mermaid · graph · [L14–38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L14-L38) · 10.93 / 4.97 px）<br>
  职责图中的请求状态管理与多模态节点没有连线，主路径恰好漏掉 rid。用 rid_to_state 作中间索引，标输入登记和回复查找两次访问，多模态改为旁支。
- **图 11.02 · P2 修改**　初始化链（Mermaid · graph · [L48–63](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L48-L63) · 4.13 / 1.88 px）<br>
  初始化方法连成串，但缺少各步创建了什么、谁会使用。按模型配置、分词器、IPC、后台接收任务列资源和就绪条件，分隔首个请求处理。
- **图 11.03 · P1 修改**　智能 Tokenizer 选择（Mermaid · graph · [L106–127](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L106-L127) · 16 / 7.84 px）<br>
  单字符串直接指向异步路径，图上没有核对启用条件的分支。对照当前实现列输入形状、相关开关和实际路径，为单条和批量各给一例。
- **图 11.04 · P2 修改**　生命周期状态图 · 两个请求分别等待自己的结果（状态 SVG · [L229–249](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L229-L249) · 4 步 · 17.91 / 15.11 px）<br>
  两条请求独立这一点清楚，R8 从有增量跳回等待的消费动作未出现。加一帧读取 R8 的 out_list 并重置等待状态，另一行维持不变，再结束 R7。
- **图 11.05 · P2 修改**　事件循环管理（Mermaid · graph · [L363–375](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L363-L375) · 16 / 8.56 px）<br>
  事件循环、后台任务与信号处理只列创建关系，服务退出过程不可见。用启动、运行、关闭三阶段区分常驻接收循环与退出通知，标明谁收尾。
- **图 11.06 · P1 重绘**　批量处理流程（Mermaid · graph · [L443–470](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L443-L470) · 16 / 11.11 px）<br>
  分词方式与等待方式放在一棵树里，终点是 API 名，没展示返回顺序。用 R7、R8 共同分词但 R8 先完成的时间线，分别画逐项输出与等待全部的结果顺序。
- **图 11.07 · P1 修改**　流式输出流程（Mermaid · sequenceDiagram · [L533–552](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L533-L552) · 12.06 / 5.48 px）<br>
  初次请求没有 TM 到调度器的投递，yield 和 SSE 封装也混作同一职责。补投递与请求登记，分开唤醒、产生增量、HTTP 编码，最后标连接终止。
- **图 11.08 · P2 重绘**　读写锁机制（Mermaid · graph · [L627–637](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L627-L637) · 16 / 8.5 px）<br>
  读者和写者指向一把锁，无法观察权重更新何时开始。用两条推理轨和一次写入轨，突出持读锁区间及更新等待，锁范围按源码核对。
- **图 11.09 · P1 修改**　取消流程 · 断开的 R7 怎样退出（时序 SVG · [L663–683](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/05-tokenizer-manager.md#L663-L683) · 4 步 · 17.92 / 13.88 px）<br>
  远端清理画在移除等待者之前，容易理解为前端等待远端回执。发出取消后分画本地移除和调度侧回收，不画无证据的先后依赖，另标 R8 继续。

<a id="p12"></a>

### 12　Scheduler 怎样选择下一批请求

**修订稿**　[Scheduler 怎样选择下一批请求](../../content/sglang/02-core-architecture/06-scheduler-deep-dive.md) · 1 张 Mermaid、1 张时间轴

原审查 P1 · 正文 · 追踪请求

**前缀已命中两项，为什么 B 仍可能不能入批？**

- **现状**　[L85–90](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/06-scheduler-deep-dive.md#L85-L90) 给出多项准入约束，[L92–112](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/06-scheduler-deep-dive.md#L92-L112) 仅演示成功，无法从一条轨迹分辨排序和准入失败。
- **改法**　固定 B 的相同输入，对照有空槽和无请求槽两次，记录候选顺序、can_run_list 与实际返回批。
- **验收**　能说明匹配长度 2 只减少新增输入，不保证本轮执行。　同读 [连续批处理](#p21)

- **图 12.01 · P1 修改**　接收、选批、结果处理（Mermaid · graph · [L16–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/06-scheduler-deep-dive.md#L16-L43) · 11.36 / 5.17 px）<br>
  图先组批再选策略，和 L87–90 的候选排序、核算、建批顺序不符。改成队列排序、实际匹配、预算与槽位检查、建批、提交、处理结果，标回等待的路径。
- **图 12.02 · P2 重绘**　两轮工作如何重叠 · CPU 如何利用设备执行的空档（状态 SVG · [L47–67](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/06-scheduler-deep-dive.md#L47-L67) · 4 步 · 17.91 / 15.11 px）<br>
  两列状态能读出谁在做事，难比较正常和重叠调度的空档。同刻度列 CPU、GPU 和结果队列，标 A 执行与准备 B 的重叠，依赖 A 时另画等待。
- **图 12.03 · P1 修改**　一条候选怎样通过 PrefillAdder · B 为何还要经过准入（时序 SVG · [L92–112](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/06-scheduler-deep-dive.md#L92-L112) · 4 步 · 17.92 / 13.88 px）<br>
  B 顺利进入执行批，读者看不到命中后被拒的判断位置。在“核算剩余”旁增加一个无请求槽的对照，标实际在哪一步停止，分开扫描结果与入选名单。

<a id="p13"></a>

### 13　Detokenizer

**修订稿**　[Detokenizer](../../content/sglang/02-core-architecture/07-detokenizer.md) · 1 张 Mermaid、1 张时序图、1 张独立 SVG

原审查 P0 · 正文 · 追踪请求

**不完整的字符该等几轮，何时可以更新已发送偏移？**

- **现状**　[L179](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L179) 从完整性检查无条件推进偏移，[L229–237](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L229-L237) 的未完成路径遇到不完整字符时只输出空串、保留偏移。[L257–288](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L257-L288) 又连换三组字符。
- **改法**　统一用“猫”的字节教学例，把增量 ID、解码缓冲、读偏移和可见文本对照，说明分片假设。
- **验收**　能解释前两批没有新增文字及末批只发送一个字的原因。　同读 [TokenizerManager](#p11)

- **图 13.01 · P2 合并**　DetokenizerManager 职责（Mermaid · graph · [L14–30](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L14-L30) · 16 / 16 px）<br>
  四个职责已由后面的增量解码图覆盖，独立罗列未显示持久状态。并入解码主图，把输入 ID、每个 rid 的 DecodeStatus 与返回文本作为三列。
- **图 13.02 · P2 修改**　事件循环（Mermaid · graph · [L78–94](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L78-L94) · 9.98 / 4.54 px）<br>
  “有输出”可能被误读为文本必须非空，消息和文本没有分开。标出收到批次、产生返回对象和某条请求增量为空的差别，旁注循环何时继续等待。
- **图 13.03 · P0 修改**　增量解码流程（Mermaid · graph · [L161–182](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L161-L182) · 5.68 / 2.58 px）<br>
  完整性检查直连更新偏移，和 L229–237 仅在新增文本完整时推进的示例冲突。从判断点分出暂存和提交，前者保持已读边界，后者仅前进新增长度，完成后清理。
- **图 13.04 · P2 合并**　UTF-8 编码问题（文本示意 · [L256–259](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L256-L259)）<br>
  两片“中”和下一图三片“猫”切分不同，无法逐帧跟踪。保留 E7、8C、AB 的可复制字节例，标这是人为分片，与实际 tokenizer 的 ID 分开。
- **图 13.05 · P2 保留**　处理策略 · 三个字节什么时候能显示为「猫」（独立 SVG · [L263](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L263) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/sglang-utf8-tail.svg) · 3 步 · 22.78 / 11.52 px）<br>
  三次到达与可见文本变化明确，适合作为本篇主例。维持字节格不动，补一行本次增量为空、为空、猫，将最后一帧连到前端交接。
- **图 13.06 · P1 重绘**　环绕缓冲区（文本示意 · [L280–288](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L280-L288)）<br>
  字符箭头难对齐偏移，八项突然切到英文示例，切片起点不明确。按同一示例给 token 边界编号，画前后两个半开区间，标上下文和待提交尾部。
- **图 13.07 · P1 修改**　数据流总结（Mermaid · sequenceDiagram · [L477–499](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/07-detokenizer.md#L477-L499) · 15.72 / 7.15 px）<br>
  一次 BatchTokenIDOut 包着整个循环，看不出跨批保留的是谁的状态。画 R7 至少两次收发和一次结束，第二次复用同一状态，结束只清理该 rid。

<a id="p14"></a>

### 14　ModelRunner

**修订稿**　[ModelRunner](../../content/sglang/02-core-architecture/08-model-runner.md) · 1 张时序图、1 张状态图

原审查 P1 · 正文 · 追踪请求

**两个请求进入同一轮前向时，设备如何知道每个位置属于谁？**

- **现状**　[L188–208](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L188-L208) 只有“保留映射”的文字，[L249–268](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L249-L268) 的图重放路径又未展示批形状判断。
- **改法**　用一组具体 ID、位置和缓存槽对照三种批对象，初始化和图捕获只作一次性前置条件。
- **验收**　能从一行设备输入反查请求和 KV 槽位，并追到返回位置。　同读 [前向模式](#p24)

- **图 14.01 · P2 重绘**　ModelRunner 职责（Mermaid · graph · [L14–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L14-L36) · 6.18 / 2.81 px）<br>
  职责、对象同图混排，注意力后端初始化悬空，加载与逐批工作容易混淆。将初始化资源放上排，下排画每批使用的权重、索引和执行后端。
- **图 14.02 · P2 修改**　初始化链（Mermaid · graph · [L46–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L46-L57) · 7.59 / 3.45 px）<br>
  初始化链没有说明各项依赖，读者难判断服务停在哪一个阶段。标通信组、权重就绪和缓存池可用的观察点，图捕获按是否启用画支路。
- **图 14.03 · P2 合并**　加载流程（Mermaid · graph · [L93–104](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L93-L104) · 10.23 / 4.65 px）<br>
  准备配置到加载后处理只有方法概称，和初始化链重复。折叠为初始化图中的权重加载步骤，附所选 loader、设备和完成标志三项。
- **图 14.04 · P1 重绘**　构建流程 · 从两条请求组装一次设备输入（时序 SVG · [L188–208](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L188-L208) · 4 步 · 17.92 / 13.88 px）<br>
  时间顺序无法表达两条请求如何按行拼接。左右排 A、B 的请求行和设备数组，以具体位置、seq_lens、out_cache_loc 为列，反向标输出归属。
- **图 14.05 · P1 修改**　主前向方法（Mermaid · graph · [L249–268](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L249-L268) · 11.3 / 5.14 px）<br>
  重放与前向模式放在同一个判断框，未标哪些形状符合重放条件。先按模式选执行路径，再标已捕获的批形状能否容纳当前批，给未命中时的去向。
- **图 14.06 · P2 合并**　捕获流程（Mermaid · graph · [L377–387](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L377-L387) · 12.99 / 5.91 px）<br>
  准备、预热、录制、存储与 CUDA Graph 专篇重复。本页只保留捕获产物和复用前提，链接图捕获篇的缓冲地址示例。
- **图 14.07 · P1 修改**　重放流程 · 已有图怎样执行一组新输入（时序 SVG · [L442–462](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L442-L462) · 4 步 · 17.92 / 13.88 px）<br>
  重放步骤没有展示随输入变化的数据与必须稳定的缓冲区。画两批不同 ID 拷进同一地址，固定输入和输出槽标号，说明重放后何时读取。
- **图 14.08 · P2 重绘**　内存布局（Mermaid · graph · [L564–577](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L564-L577) · 16 / 9.88 px）<br>
  四个内存名目都从 GPU 发散，无法区分常驻和按轮临时占用。按生命周期列加载后、捕获后、运行峰值三列，区分持久分配与暂存，避免无依据比例。
- **图 14.09 · P2 修改**　数据流总结（Mermaid · graph · [L614–639](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/02-core-architecture/08-model-runner.md#L614-L639) · 7.24 / 3.29 px）<br>
  单线串三种批对象到 next_token_ids，未交代谁转换、哪些索引不变。在每条边上标对象创建者及保留的请求顺序，末端补回对应调度行。

<a id="p15"></a>

## 15　内存与缓存篇

**修订稿**　[内存与缓存篇](../../content/sglang/03-memory-cache/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**命中后应查前缀树还是内存池？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/_index.md#L5) 仅罗列四篇主题，没给逻辑和物理的分界。
- **改法**　用四行索引表对应容量、匹配、寻址和回收，链接各篇主例。
- **验收**　能把查命中长度和查实际地址分开。　同读 [KV Cache 基础](#p16)

<a id="p16"></a>

### 16　KV Cache 基础

**修订稿**　[KV Cache 基础](../../content/sglang/03-memory-cache/09-kv-cache-basics.md) · 1 张状态图

原审查 P1 · 正文 · 理解缓存

**四千个位置的 KV 需要多大，最多放几条请求？**

- **现状**　[L134–139](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L134-L139) 将 131072 字节叫 128 KB，[L168–171](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L168-L171) 不同模型缺各自参数，[L425–449](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L425-L449) 再按二进制换算。
- **改法**　统一 KiB、MiB，按层数、KV 头数、头维度列可复算表，MLA 单算并区分容量与准入。
- **验收**　示例每位置 128 KiB，4096 个位置 512 MiB。　同读 vLLM · [KV Cache 概念](03-vllm.md#p12)

- **图 16.01 · P2 合并**　自回归生成的问题（Mermaid · graph · [L16–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L16-L32) · 16 / 14.56 px）<br>
  逐个生成的重复框没有指明新增与重复计算的位置。与有缓存路径上下对齐，以两位置提示加一个新输入对照两轮 K/V 投影数。
- **图 16.02 · P1 重绘**　KV Cache 的解决方案（Mermaid · graph · [L40–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L40-L57) · 8.31 / 3.78 px）<br>
  计算和存入 Cache 画成顺序框，读旧历史与追加新位置无法分辨。用三格表示历史两项和新增一项，箭头分别标读取与写入，查询只从新输入生成。
- **图 16.03 · P2 修改**　Prefill vs Decode（Mermaid · graph · [L84–110](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L84-L110) · 4.47 / 2.03 px）<br>
  两阶段各列一行，首个输出和下一轮输入缺少对应位置。将首个采样 x 连向解码输入，标输入长度 N 和写入 x 后缓存长度 N＋1。
- **图 16.04 · P1 重绘**　批量推理内存（Mermaid · graph · [L144–155](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L144-L155) · 16 / 9.89 px）<br>
  80 GB 分叉到三个组件，不表示各自容量，还将临时张量粗定为几百 MB。统一字节口径画总量、实测常驻及预留、剩余 KV，标每条 4K 的占用。
- **图 16.05 · P2 合并**　传统连续存储的问题（Mermaid · graph · [L261–271](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L261-L271) · 16 / 8.57 px）<br>
  两条连续请求的列表看不出为什么新分配失败。固定六页空间，释放中间页后示范连续两页不足，再与分页取非相邻空页对照。
- **图 16.06 · P2 修改**　分页存储（Mermaid · graph · [L280–300](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L280-L300) · 16 / 8.91 px）<br>
  请求指向物理页但没有逻辑次序，未解释第六页的状态。按 [1,3,5]、[2,4] 列两张页表，标 P6 空闲，逐步查第二个逻辑页。
- **图 16.07 · P1 修改**　2. Group Query Attention (GQA)（Mermaid · graph · [L352–367](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L352-L367) · 15.22 / 6.92 px）<br>
  只画 Q 到 K 的连边，减少多少 V 及其缓存没有表达。把每对 K/V 画为一格，按同样四个 Q 对照四组与两组，标每位置字节比。
- **图 16.08 · P1 重绘**　3. Multi-head Latent Attention (MLA)（Mermaid · graph · [L377–388](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/09-kv-cache-basics.md#L377-L388) · 10.46 / 4.76 px）<br>
  低秩压缩、解压五个框不能说明缓存了哪些维度。按指定模型列每层实际保存的潜在向量和位置部分，分别标长度与字节，再汇总。

<a id="p17"></a>

### 17　RadixAttention 如何复用共同前缀

**修订稿**　[RadixAttention 如何复用共同前缀](../../content/sglang/03-memory-cache/10-radix-attention.md) · 1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 理解缓存

**两个 token 相同，就是跳过两个输入位置吗？**

- **现状**　[L8–62](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/10-radix-attention.md#L8-L62) 在同一页用数字、英文、系统提示三种树，设备驻留和主机命中只在文字中。
- **改法**　保留 A/B 一棵树，标匹配长度、锁和设备索引，增加主机有副本但未搬回的对照，接内存池篇。
- **验收**　能分别读出相同长度、设备命中与实际新增位置。　同读 [哪些前缀可以驱逐](#p19)

- **图 17.01 · P2 修改**　开篇 · RadixAttention 如何复用共同前缀 · Radix 树在第一个不同的 token 处分叉（独立 SVG · [L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/10-radix-attention.md#L8) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/sglang-radix.svg) · 3 步 · 23.79 / 12.04 px）<br>
  [11,12] 分裂过程清楚，末帧缺共享的物理索引。给同一条边标两个设备槽和锁状态，分叉后分别显示 A、B 的后缀槽，标页大小为 1。
- **图 17.02 · P2 删除**　什么是 Radix Tree（Mermaid · graph · [L27–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/10-radix-attention.md#L27-L39) · 16 / 8.21 px）<br>
  另起 hello 与 good 的字符串树，读者要重新建立映射。在数字树旁用一句话说明连续 token 可以压在同一条边上，保留分裂动作。
- **图 17.03 · P1 重绘**　Token 序列的 Radix Tree（Mermaid · graph · [L50–62](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/10-radix-attention.md#L50-L62) · 11.51 / 5.23 px）<br>
  SYS 与问答占位符只说明分支，没解释 HiCache 如何影响可用前缀。沿用 11、12，分层标设备、主机和待搬回的槽，标实际可以跳过的前缀。

<a id="p18"></a>

### 18　内存池管理

**修订稿**　[内存池管理](../../content/sglang/03-memory-cache/11-memory-pool.md) · 1 张状态图

原审查 P0 · 正文 · 理解缓存

**B 只新增两个位置，四个输入的槽位从哪里来？**

- **现状**　[L529](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/11-memory-pool.md#L529) 用二元解包，与前篇 [L14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/10-radix-attention.md#L14) 的 MatchResult 契约不符。[L549](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/11-memory-pool.md#L549) 引用未定义 new_node，[L550](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/11-memory-pool.md#L550) 注明“如果未被缓存”却无条件释放。
- **改法**　按 0.5.23 核实接口，明确伪代码与可运行例，分清请求行、槽分配和树引用的所有者。
- **验收**　B 归还请求行后，仍被 A 引用的两个槽不应重分配。　同读 [RadixAttention 如何复用共同前缀](#p17)

- **图 18.01 · P1 重绘**　整体设计（Mermaid · graph · [L16–28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/11-memory-pool.md#L16-L28) · 11.19 / 5.09 px）<br>
  串联两个池把逻辑映射和设备存储当成前后处理节点。给定请求行 7 和四个物理槽号，逐列连到实际存储，说明共享与新分配的两段。
- **图 18.02 · P2 修改**　内存布局（Mermaid · graph · [L288–306](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/11-memory-pool.md#L288-L306) · 14.15 / 6.43 px）<br>
  各层只写形状，找不到同一个 token 在不同层的 K、V。横轴统一物理槽号，纵轴分层内 K/V，沿同一编号高亮跨层位置，注明示意布局。
- **图 18.03 · P1 重绘**　分页原理（Mermaid · graph · [L314–330](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/11-memory-pool.md#L314-L330) · 15.89 / 7.23 px）<br>
  逻辑序列、页表和两页各自独立，两个相邻页也看不出分页价值。以 t0–t7、页长 4 映射物理页 5 与 2，突出 t3、t4 跨页后的偏移重置。
- **图 18.04 · P1 修改**　完整分配流程 · 请求行怎样连到分散的 KV 槽（时序 SVG · [L503–523](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/11-memory-pool.md#L503-L523) · 4 步 · 17.92 / 13.88 px）<br>
  只描述借一行和分配后缀，没有显示合成后的数组。在取得共享槽与两个新槽后展示请求行的四个值，加结束时归还行与保留缓存的分支。

<a id="p19"></a>

### 19　哪些前缀可以驱逐

**修订稿**　[哪些前缀可以驱逐](../../content/sglang/03-memory-cache/12-eviction-policy.md) · 1 张状态图

原审查 P1 · 正文 · 理解缓存

**最久没使用的前缀为何仍不能驱逐？**

- **现状**　[L6–8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/12-eviction-policy.md#L6-L8) 提到父子与请求锁，[L39–53](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/12-eviction-policy.md#L39-L53) 排序例仅列四个独立叶子，缺父节点何时加入候选。
- **改法**　沿用前缀树中共享节点，先按锁和子节点筛选，再比访问时刻，末帧做实际回收。
- **验收**　能指出 D 被锁时选 C，以及删叶后哪个父节点才有资格。　同读 [内存池管理](#p18)

- **图 19.01 · P1 重绘**　缓存池为什么需要腾出空位（Mermaid · graph · [L20–31](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/12-eviction-policy.md#L20-L31) · 15.97 / 7.26 px）<br>
  权重→KV→临时张量误示依赖，没画回收前的空间缺口。改为分配器缺两个槽的快照，标受保护前缀及可回收的叶子，释放后重查容量。
- **图 19.02 · P2 修改**　读一遍 LRU 的候选排序 · LRU 先筛叶子，再比较时间（状态 SVG · [L35–51](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/03-memory-cache/12-eviction-policy.md#L35-L51) · 3 步 · 17.91 / 15.11 px）<br>
  两种锁状态按帧播放，容易理解成 D 已驱逐后又锁住。分成相同初态的左右对照，先灰掉受锁叶子，再按时间高亮 D=2 或 C=5。

<a id="p20"></a>

## 20　批处理与调度篇

**修订稿**　[批处理与调度篇](../../content/sglang/04-batching-scheduling/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**从排队到运行，每一轮要决定什么？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/_index.md#L5) 并列批处理、分块、策略和模式，容易混淆排序与执行。
- **改法**　用小表说明候选、准入、每轮输入和前向模式各由哪篇解释。
- **验收**　知道先查排序还是查模式。　同读 [连续批处理](#p21)

<a id="p21"></a>

### 21　连续批处理

**修订稿**　[连续批处理](../../content/sglang/04-batching-scheduling/13-continuous-batching.md) · 2 张时间轴

原审查 P1 · 正文 · 理解调度

**三槽中哪条先结束，下一轮是谁补位？**

- **现状**　[L69–71](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L69-L71) 先结束 R3、R1，[L87–94](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L87-L94) 先结束 R1、R2。若为独立示例，未交代长度为何变了。[L350–374](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L350-L374) 的吞吐也缺来源。
- **改法**　按统一到达与输出长度导出每轮表，区分结束、释放和下一轮准入，性能结论附实验条件。
- **验收**　读者从两种图读到相同的 R4、R5 入批次序。　同读 vLLM · [连续批处理机制](03-vllm.md#p19)

- **图 21.01 · P2 合并**　工作方式（Mermaid · graph · [L16–26](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L16-L26) · 9.86 / 4.48 px）<br>
  两批之间的等待只占一个框，看不到短请求结束后的空位。与静态时序合成三槽横轴，标 R1、R2 先结束、R3 最晚，下一批何时开始。
- **图 21.02 · P1 重绘**　问题分析（Mermaid · sequenceDiagram · [L30–50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L30-L50) · 12.17 / 5.53 px）<br>
  图中由请求向 GPU 发送完成消息，执行与客户端等待混淆。改画每槽的执行区间与队列轨，分开标 R1 已完成和 R4 尚未获准。
- **图 21.03 · P1 合并**　核心思想（Mermaid · graph · [L66–75](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L66-L75) · 12.2 / 5.55 px）<br>
  相邻示例同名，R3 先结束与上文 R3 最长、下图 R1 最短不能直接对照。以 R1、R2 先后完成为准，改成同一数据生成的逐轮批成员列表。
- **图 21.04 · P1 修改**　动态调整 · 三个执行位置怎样换人（状态 SVG · [L79–95](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L79-L95) · 3 步 · 17.91 / 15.11 px）<br>
  换人顺序清楚，却缺到达和完成时刻，难与静态图比较。保留 R4 占槽 0、R5 占槽 1，补每条剩余输出和等待队列，标入批在下一轮。
- **图 21.05 · P2 合并**　两个阶段的特点（Mermaid · graph · [L103–122](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L103-L122) · 16 / 16 px）<br>
  预填充与解码的单请求流程已经在 KV 章出现。这里给 R4 标预填充，给 R2、R3 标解码，说明同轮各自贡献多少输入。
- **图 21.06 · P2 修改**　请求状态流转（Mermaid · stateDiagram-v2 · [L204–212](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L204-L212) · 16 / 16 px）<br>
  等待、预填充、解码按单一成功路径排列，缺跨轮的预填充。注明教学状态，在预填充加未完成的自环和到达停止条件的出口，引向分块篇。
- **图 21.07 · P1 重绘**　动态批次大小（Mermaid · graph · [L265–275](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L265-L275) · 11.81 / 5.37 px）<br>
  “检查资源”到“应用限制”没有值，无法重现最终批大小。给定三请求、两空槽及剩余 token 预算，逐一扣减并标出被挡住的具体条件。
- **图 21.08 · P2 删除**　影响因素（Mermaid · graph · [L308–321](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/13-continuous-batching.md#L308-L321) · 16 / 11.82 px）<br>
  多个因素指向吞吐，箭头既没有条件也没有观测值。改成固定请求集的测量表，分列实际批量、命中输入数、输出数量、耗时和延迟。

<a id="p22"></a>

### 22　Chunked Prefill

**修订稿**　[Chunked Prefill](../../content/sglang/04-batching-scheduling/14-chunked-prefill.md) · 1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 理解调度

**160 个位置拆三段后，正在解码的请求能在哪些轮次推进？**

- **现状**　[L52–56](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L52-L56) 从 160 改为 10240，[L310–327](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L310-L327) 的毫秒数和百分比未说明测量条件，[L370](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L370) 的完成节点不可达。
- **改法**　先用一个例子分开交替调度与混合批，再固定负载量 TTFT、ITL 与吞吐，给停止规则。
- **验收**　能算出 64＋64＋32，并说明只有执行时间才能换算 ITL。　同读 [连续批处理](#p21)

- **图 22.01 · P2 重绘**　问题场景（Mermaid · graph · [L16–26](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L16-L26) · 16 / 10.48 px）<br>
  长请求和等待请求都只有名词，缺触发阻塞的执行区间。画不分块的 P 占用设备，D 的两个输出之间标出等待，与下一图共用输入。
- **图 22.02 · P2 合并**　延迟分析（文本示意 · [L36–44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L36-L44)）<br>
  1000 ms 的额外等待只列最坏情形，未交代到达点。配合下方 160 个位置的例子，固定同一请求到达时刻，分开讲排班轮次和另需测量的毫秒数。
- **图 22.03 · P2 保留**　一个长提示和一个正在生成的请求 · 160 个提示位置怎样拆成三块（独立 SVG · [L54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L54) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/sglang-prefill-turns.svg) · 5 步 · 22.78 / 11.52 px）<br>
  上方按位置数拆 64、64、32，下方显示 D 获得两次推进，单位区分有价值。把条长表示 token 数的说明放到首帧，另列执行顺序 P、D、P、D、P。
- **图 22.04 · P1 修改**　Mixed ForwardMode（Mermaid · graph · [L149–165](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L149-L165) · 15.08 / 6.86 px）<br>
  切回 1K 和多条解码请求，难分辨混合批与前图交替。用同一 P、D，单轮并排 64 个提示位置和一个解码位置，标总预算至少 65。
- **图 22.05 · P1 修改**　平衡策略（Mermaid · graph · [L239–255](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L239-L255) · 14.12 / 6.42 px）<br>
  “Decode 饿死”无判据，易被当成现行调度器的固定判断。标注调优思路，用等待轮数或输出间隔与目标比较，限制后记录两类请求的变化。
- **图 22.06 · P1 修改**　延迟对比（文本示意 · [L309–319](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L309-L319)）<br>
  500、600、60 ms 没有模型、并发或计时来源。若保留则标教学假设，按输出时间戳算 ITL。实测表另列同负载下的首 token 与间隔分位数。
- **图 22.07 · P1 修改**　3. 调优流程（Mermaid · graph · [L364–377](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/14-chunked-prefill.md#L364-L377) · 16 / 13.43 px）<br>
  稳定和不稳定都回到监控，完成节点没有入边。限定候选分块大小，满足 ITL 目标后比较 TTFT 和吞吐，候选耗尽时选取已验证配置。

<a id="p23"></a>

### 23　队列顺序与缓存感知调度

**修订稿**　[队列顺序与缓存感知调度](../../content/sglang/04-batching-scheduling/15-schedule-policy.md) · 1 张状态图

原审查 P1 · 正文 · 理解调度

**R2 排在第一位，为什么不一定执行？**

- **现状**　[L25–33](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/15-schedule-policy.md#L25-L33) 的匹配长度按原顺序排列，LPM 行已重排，同列对应错位。[L43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/15-schedule-policy.md#L43) 没给真实准入结果。
- **改法**　保持请求和长度绑定，增加相同预算下的准入列，和调度器篇的 PrefillAdder 对照。
- **验收**　能读出 R2 命中 32、R3 命中 16，并判断驱逐后的队首。　同读 [RadixAttention 如何复用共同前缀](#p17)

- **图 23.01 · P1 重绘**　对照 FCFS 与 LPM · 同一队列的两种顺序（状态 SVG · [L19–35](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/15-schedule-policy.md#L19-L35) · 3 步 · 17.91 / 15.11 px）<br>
  FCFS 和 LPM 两行共用一行长度，错把第一列的 0 配给 R2。把每条请求画成携带长度的卡片，重排后仍显示 R2=32，驱逐后标 R3=16 排首位。

<a id="p24"></a>

### 24　前向模式

**修订稿**　[前向模式](../../content/sglang/04-batching-scheduling/16-forward-modes.md) · 2 张状态图

原审查 P1 · 正文 · 理解调度

**同批既有分块输入又有解码时，ForwardBatch 里装了什么？**

- **现状**　[L188–201](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L188-L201)、269–285 两类实现以 pass 结束，读者无法由代码还原输入。[L327–350](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L327-L350) 只覆盖四种基础模式。
- **改法**　按真实批字段列每种模式的输入位置、索引和输出，示意分支显式限制场景，投机另接专篇。
- **验收**　可据位置数量区分混合、纯解码和验证批。　同读 [ModelRunner](#p14)

- **图 24.01 · P2 重绘**　模式关系图（Mermaid · graph · [L30–51](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L30-L51) · 16 / 10.16 px）<br>
  分类、组合和状态切换共用同类箭头，IDLE 等还独立悬挂。用模式、触发工作、输入形状三列表，普通、投机和特殊后端按组排列。
- **图 24.02 · P1 修改**　特点（Mermaid · graph · [L63–73](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L63-L73) · 10.54 / 4.79 px）<br>
  EXTEND 图默认整段输入，没有扣除已命中的旧位置。画四输入中 11、12 已缓存，仅把 21、22 放入新增序列，标前缀长和扩展长。
- **图 24.03 · P2 修改**　特点（Mermaid · graph · [L106–116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L106-L116) · 10.96 / 4.98 px）<br>
  “单个 Token”易误认整个解码批只含一个位置。并排两条请求，各出一个位置，标不同序列长度和两个写槽，分行返回采样结果。
- **图 24.04 · P1 重绘**　特点（Mermaid · graph · [L150–167](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L150-L167) · 15.26 / 6.94 px）<br>
  四个框汇入统一计算，看不到 1K 提示和三条解码在数组内怎样排列。用连续位置条标出 1024＋3 个输入，保留分段边界与对应请求索引。
- **图 24.05 · P2 修改**　特点（Mermaid · graph · [L214–225](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L214-L225) · 16 / 10.56 px）<br>
  两个 DP rank 都指向同步屏障，未说明空闲方为何需要参加。标明依赖该同步的具体并行配置，列两侧本地输入数及必须共同参加的步骤。
- **图 24.06 · P2 保留**　TARGET_VERIFY · 验证批一次检查三个草稿位置（状态 SVG · [L251–267](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L251-L267) · 3 步 · 17.91 / 15.11 px）<br>
  通过 A、B 和用 X 替代 C 的区别直观。保留三格，补目标模型一次计算的输入位置与最终提交行，链接投机篇完整成本示例。
- **图 24.07 · P1 修改**　调度器决策（Mermaid · graph · [L327–350](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/04-batching-scheduling/16-forward-modes.md#L327-L350) · 10.48 / 4.77 px）<br>
  无 Extend 且无 Decode 就指向 IDLE，省略适用的并行条件与其他模式。把图题限定普通调度示例，明确允许混合和需空批参与的条件，特殊验证另列。

<a id="p25"></a>

## 25　性能优化篇

**修订稿**　[性能优化篇](../../content/sglang/05-performance/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**编译、捕获、量化和投机分别改善哪个环节？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/_index.md#L5) 只列技术，未给选用依据。
- **改法**　用表对照 CPU 提交、算子执行、容量和提交长度，标每项应测指标。
- **验收**　从瓶颈能跳到一种可验证的优化。　同读 [性能分析](#p40)

<a id="p26"></a>

### 26　CUDA Graph

**修订稿**　[CUDA Graph](../../content/sglang/05-performance/17-cuda-graph.md) · 1 张状态图、1 张时间轴

原审查 P1 · 正文 · 优化进阶

**重放能省掉哪些 CPU 提交，为什么不一定省同样多的端到端时间？**

- **现状**　[L399–411](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/17-cuda-graph.md#L399-L411) 把 50 次提交与设备耗时直接相加，只适用于开销均暴露的例子。
- **改法**　先画串行假设与可重叠路径，再列捕获形状、命中比例和图池开销，连接性能分析篇。
- **验收**　能解释 2.5 到 2.01 ms 的条件并指出应采哪些时间戳。　同读 [前向模式](#p24)

- **图 26.01 · P1 重绘**　CPU 开销问题（Mermaid · sequenceDiagram · [L16–30](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/17-cuda-graph.md#L16-L30) · 16 / 10.43 px）<br>
  调用与执行按消息先后排，读者难看出 CPU 能先提交下一次操作。画同一批次 CPU 提交和 GPU 执行两轨，标出设备真正等待下一次提交的间隙。
- **图 26.02 · P1 合并**　CUDA Graph 解决方案 · 一次图重放提交三个操作（时序 SVG · [L41–61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/17-cuda-graph.md#L41-L61) · 4 步 · 17.92 / 13.88 px）<br>
  三个操作单独演示，和上图无等长刻度可比较。在同一时间轴另画一次图重放提交三个操作，标未省掉的计算和输入拷贝。
- **图 26.03 · P2 保留**　基本概念（Mermaid · graph · [L69–82](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/17-cuda-graph.md#L69-L82) · 16 / 7.86 px）<br>
  四个 kernel 的分叉与汇合适合解释依赖约束。保留菱形依赖，给边标前序输出，注明两个独立节点可并发但实际重叠取决于资源。
- **图 26.04 · P2 修改**　捕获步骤（Mermaid · graph · [L165–175](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/17-cuda-graph.md#L165-L175) · 11.81 / 5.37 px）<br>
  分配、预热、捕获和存储只写动作，没有留下重放需要的对象。选定一档批量，标输入地址、图实例和输出缓冲的创建时刻及后续复用。
- **图 26.05 · P1 修改**　重放步骤（Mermaid · graph · [L234–244](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/17-cuda-graph.md#L234-L244) · 12.49 / 5.68 px）<br>
  从准备到提取只有成功路径，没说遇到未捕获形状如何处理。按所选后端补形状检查、填充或普通执行，标复制目标地址和只取有效行。

<a id="p27"></a>

### 27　Torch Compile

**修订稿**　[Torch Compile](../../content/sglang/05-performance/18-torch-compile.md) · 1 张状态图

原审查 P1 · 正文 · 优化进阶

**怎样知道编译实际省掉了一次中间张量写回？**

- **现状**　[L48–68](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/18-torch-compile.md#L48-L68) 用逐元素算术，[L74–82](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/18-torch-compile.md#L74-L82) 换成两层线性网络便声称自动融合，缺实际生成代码或 profiler 证据。
- **改法**　固定同一个函数，先检查中间值是否落显存，再分别记录首次编译、重用与稳态，关联 PyTorch 编译篇。
- **验收**　能根据捕获记录说明实际 kernel 数和首轮成本。　同读 PyTorch · [编译器栈概览](01-pytorch.md#p42)

- **图 27.01 · P2 修改**　什么是 torch.compile（Mermaid · graph · [L16–27](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/18-torch-compile.md#L16-L27) · 16 / 16 px）<br>
  从 Python 一路走到优化代码，读者看不到相同形状的重复调用。画首次编译与缓存命中两条路径，在入口标形状与条件变化，标明何时可能重新编译。
- **图 27.02 · P2 重绘**　观察中间张量的读写 · 两个逐元素算子共用一份中间值（状态 SVG · [L48–68](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/18-torch-compile.md#L48-L68) · 4 步 · 17.91 / 15.11 px）<br>
  最后一帧把数字 3 改为“寄存器”，位置和数值混在一行。并排画未融合与融合的 2→3→9，分显存和寄存器两轨，数中间量读写次数。
- **图 27.03 · P2 修改**　组合使用（Mermaid · graph · [L91–100](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/18-torch-compile.md#L91-L100) · 16 / 7.35 px）<br>
  把编译和图捕获串成必经路线，看不出两者独立贡献。按仅编译、仅重放和组合分列优化对象，给四组含基线的可比测量项。

<a id="p28"></a>

### 28　量化

**修订稿**　[量化](../../content/sglang/05-performance/19-quantization.md) · 1 张状态图

原审查 P1 · 正文 · 优化进阶

**权重缩放前后点积不变，量化误差又来自哪里？**

- **现状**　[L61–82](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/19-quantization.md#L61-L82) 给固定精度损失却没有指标，[L100–103](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/19-quantization.md#L100-L103) 到量化时只写待评估，[L117–120](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/19-quantization.md#L117-L120) 用 Python 围栏包自然语言。
- **改法**　给定校准范围、位宽和舍入方法，完成一个非整格权重例子，指标与设备支持分开说。
- **验收**　能算出还原权重和点积差，分清存储比例与任务质量。　同读 vLLM · [量化技术](03-vllm.md#p29)

- **图 28.01 · P2 重绘**　为什么需要量化（Mermaid · graph · [L14–24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/19-quantization.md#L14-L24) · 14.47 / 6.58 px）<br>
  140 GB 只与一张 80 GB 卡对照，未说明降精度后仍需留空间。用同一轴画 70B 的理想权重 140、70、35 GB，另标量化元数据、KV 与运行时。
- **图 28.02 · P2 重绘**　量化方式（Mermaid · graph · [L33–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/19-quantization.md#L33-L40) · 16 / 7.87 px）<br>
  三个互不相连的名称不能说明各类低精度出现在何处。沿一次线性层和注意力前向分别指出权重、激活、历史 KV 的存储位置与转换点。
- **图 28.03 · P1 修改**　FP8（文本示意 · [L56–62](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/19-quantization.md#L56-L62)）<br>
  E4M3 与 E5M2 的位数可核对，但约 1% 精度损失没有任务和指标。用八格位图对照指数和尾数，注明 50% 仅比较元素字节，质量留给同一数据集测量。
- **图 28.04 · P1 修改**　AWQ (Activation-aware Weight Quantization) · 通道缩放怎样保留点积（状态 SVG · [L88–104](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/19-quantization.md#L88-L104) · 3 步 · 17.91 / 15.11 px）<br>
  浮点等价的例子成立，最后一帧没有量化值，无法比较误差。补一组不能精确表示的权重，列缩放前后取整、反量化数值和相对原点积的差。
- **图 28.05 · P1 修改**　选择量化方法（Mermaid · graph · [L238–261](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/19-quantization.md#L238-L261) · 16 / 9.85 px）<br>
  无现成权重时直接指向 FP8，漏掉官方后端支持和显存余量。先检查硬件及实现可用性，再按权重格式和预算筛选，用验证集质量决定是否接受。

<a id="p29"></a>

### 29　投机解码

**修订稿**　[投机解码](../../content/sglang/05-performance/20-speculative-decoding.md) · 1 张状态图

原审查 P1 · 正文 · 优化进阶

**为什么草稿通过两个，本轮却可以提交三个？**

- **现状**　[L85–107](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/20-speculative-decoding.md#L85-L107) 使用未传入的 draft_probs，且没有交代全通过时如何收尾，[L252](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/20-speculative-decoding.md#L252) 的成本估算难与前面对应。
- **改法**　沿 A、B、C、D 两条验证结果解释提议、接受、替代和额外输出，用提交总量作成本分母。
- **验收**　能区分通过两项后提交 ABX 与全部通过时的处理。　同读 vLLM · [投机解码](03-vllm.md#p28)

- **图 29.01 · P2 合并**　自回归生成的瓶颈（Mermaid · graph · [L14–24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/20-speculative-decoding.md#L14-L24) · 16 / 16 px）<br>
  连续“等待”没有显示普通生成在等待什么。将目标模型逐步前向作为同图基线，标前一输出是下一输入，用相同提交数比较。
- **图 29.02 · P1 重绘**　推测解码思想（Mermaid · graph · [L30–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/20-speculative-decoding.md#L30-L43) · 11.24 / 5.11 px）<br>
  Draft 的多个候选合成一框，读者看不到连续提议成本。按序画四次提议和一次目标验证，分开标候选数、被接受前缀和最终提交长度。
- **图 29.03 · P2 修改**　完整流程 · 四个草稿 token 演算一次验证（时序 SVG · [L56–80](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/20-speculative-decoding.md#L56-L80) · 5 步 · 17.92 / 13.88 px）<br>
  ABX 轨迹清楚，但失效的 D 和下一轮起点藏在说明。用候选行划去 C、D，输出行写 A、B、X，反向箭头从 X 连接下一轮草稿输入。
- **图 29.04 · P2 修改**　EAGLE（Mermaid · graph · [L118–128](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/20-speculative-decoding.md#L118-L128) · 11.68 / 5.31 px）<br>
  目标隐藏状态到预测层只有一个箭头，缺该步 token 及位置关系。按采用的 EAGLE 变体核对输入，标已有上下文、特征、候选位置与目标模型验证返回。
- **图 29.05 · P1 修改**　树形推测（Mermaid · graph · [L283–296](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/20-speculative-decoding.md#L283-L296) · 16 / 8.21 px）<br>
  候选树只标 A、B 分支，不知哪些节点能互相看见。高亮被选根到叶路径，画兄弟分支的屏蔽格，标实际验证节点数和提交前缀长度。
- **图 29.06 · P1 重绘**　选择方法（Mermaid · graph · [L345–364](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/05-performance/20-speculative-decoding.md#L345-L364) · 16 / 10.47 px）<br>
  有 EAGLE 权重就选 EAGLE，没有重复时仍可选 NGRAM，缺性能判断。列可用方案和代表请求，包含普通解码，按每个已提交 token 的耗时与延迟目标选择。

<a id="p30"></a>

## 30　分布式与并行篇

**修订稿**　[分布式与并行篇](../../content/sglang/06-distributed/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**层内、层间和专家间各交换什么？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/_index.md#L5) 只写三种并行的名称，读者看不到拆分维度。
- **改法**　并列表格列切分对象、一次通信的载荷与示例入口，避免重复三幅总图。
- **验收**　能把通信热点定位到相应篇章。　同读 vLLM · [分布式推理](03-vllm.md#p30)

<a id="p31"></a>

### 31　张量并行

**修订稿**　[张量并行](../../content/sglang/06-distributed/21-tensor-parallelism.md) · 1 张状态图、1 张时间轴

原审查 P1 · 正文 · 并行进阶

**一层拆成两卡后，哪一步拼接，哪一步求和？**

- **现状**　[L283](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L283) 用头数整除，没说明 KV 头不足时的适用边界。[L315–317](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L315-L317) 给“实际加速”但无环境，[L331](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L331) 的 TP8 没有入边。
- **改法**　先用一个小矩阵算通，再把形状映射到八个 Q 头和四个 KV 头，最后讲可行配置与测量。
- **验收**　两卡局部和可复原单卡结果，能指出各自 KV 头。　同读 vLLM · [分布式推理](03-vllm.md#p30)

- **图 31.01 · P2 合并**　为什么需要张量并行（Mermaid · graph · [L14–22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L14-L22) · 16 / 9.7 px）<br>
  70B 与单卡容量的示意重复量化篇，未给分卡后的余量。压缩成一行估算，展示两卡理想每卡 70 GB 权重和未计的 KV 与临时开销。
- **图 31.02 · P2 合并**　TP vs DP vs PP（Mermaid · graph · [L28–35](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L28-L35) · 16 / 16 px）<br>
  三个独立名词框无法看出同一份权重如何分布。移入栏目对照表，本页只画两块 GPU 各自持有的权重分片和输入。
- **图 31.03 · P1 修改**　线性层切分（Mermaid · graph · [L51–66](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L51-L66) · 13.72 / 6.24 px）<br>
  用切片字符串表示列并行，未直接看出输出的每一列来自哪卡。画小矩阵竖切，X 在两卡相同，输出按列保留或拼接，标下一层何时可直接消费。
- **图 31.04 · P2 保留**　线性层切分 · 行并行的两个局部和（状态 SVG · [L77–93](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L77-L93) · 3 步 · 17.91 / 15.11 px）<br>
  2×4 与 3×5 两个局部积能够直接验算归约。保留末帧两卡各得 23，连回上文输入 [2,3] 与对应的两个行分片。
- **图 31.05 · P1 修改**　注意力层并行（Mermaid · graph · [L104–127](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L104-L127) · 12.41 / 5.64 px）<br>
  KV 两节点没有输入边，局部 Attention 结果直接接归约，缺输出投影。两卡各标 4Q 和 2KV 对应来源，各自完成局部注意力及行切输出投影后再求和。
- **图 31.06 · P1 重绘**　通信与计算重叠（Mermaid · sequenceDiagram · [L224–241](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L224-L241) · 15.53 / 7.06 px）<br>
  将第 N 层归约和同批下一层计算直接并列，未交代数据依赖。分计算与通信轨，圈出需要等待归约结果的边，只把可独立执行的另一批工作画成重叠。
- **图 31.07 · P1 重绘**　选择 TP Size（Mermaid · graph · [L321–340](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/21-tensor-parallelism.md#L321-L340) · 16 / 11.55 px）<br>
  TP8 孤立，按模型体积分流的固定门槛没看单卡容量与 KV 预算。逐候选计算每卡权重、缓存和保留量，排除不支持切分的组合，再按互联和实测选型。

<a id="p32"></a>

### 32　流水线并行

**修订稿**　[流水线并行](../../content/sglang/06-distributed/22-pipeline-parallelism.md) · 1 张 Mermaid、1 张时间轴

原审查 P1 · 正文 · 并行进阶

**三段流水线送入四个微批，有多少设备时间空着？**

- **现状**　[L80](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/22-pipeline-parallelism.md#L80) 给 6 个空闲时隙，[L252–258](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/22-pipeline-parallelism.md#L252-L258) 直接换成四段八批。[L264–266](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/22-pipeline-parallelism.md#L264-L266) 估算激活没列同时在途的前提。
- **改法**　先用原图核算 6/18，再改变一个变量，明确等时、忽略传输和激活驻留假设。
- **验收**　能推导共 6 个时隙、12 个活跃格和三分之一空闲比例。　同读 [张量并行](#p31)

- **图 32.01 · P2 修改**　层间切分（Mermaid · graph · [L14–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/22-pipeline-parallelism.md#L14-L32) · 16 / 16 px）<br>
  层间切分图和下文三段流水线的 stage 数没有衔接。主例固定三段，明确每段层范围和传向下一段的激活，混合并行另立配置。
- **图 32.02 · P2 保留**　流水线怎样填满，又怎样排空 · 四个微批次依次穿过三个 stage（时间轴 SVG · [L54–81](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/22-pipeline-parallelism.md#L54-L81) · 5 步 · 21.94 / 11.1 px）<br>
  M0–M3 的填充和排空位置完整，可直接数 18 个格子。用纹理区分六个空闲格，末帧标 6/18，给下文公式同一组参数。
- **图 32.03 · P2 修改**　混合并行（Mermaid · graph · [L214–231](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/22-pipeline-parallelism.md#L214-L231) · 16 / 7.93 px）<br>
  两个 stage 之间只连一条 P2P，未标哪些 rank 发送和接收。保留组内双向归约，按本例映射标出跨段 rank 对与激活形状。

<a id="p33"></a>

### 33　专家并行

**修订稿**　[专家并行](../../content/sglang/06-distributed/23-expert-parallelism.md) · 1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 并行进阶

**门控选到远端专家后，结果怎样回到原 token 的位置？**

- **现状**　[L87](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/23-expert-parallelism.md#L87) 只画两卡对称交换，[L333–345](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/23-expert-parallelism.md#L333-L345) 的通信量和效率没有说明 top-k 与本地占比。
- **改法**　在相同拓扑下补本地命中和偏载两例，区分选路副本数、实际远端字节和最慢 rank。
- **验收**　能按选路表复原输出顺序并数出跨卡副本。　同读 Mooncake · [Module 07 - Expert Parallelism 概览](06-mooncake.md#p37)

- **图 33.01 · P2 修改**　混合专家模型（Mermaid · graph · [L14–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/23-expert-parallelism.md#L14-L40) · 11.16 / 5.07 px）<br>
  路由器指向全部专家，难区分可选集合与单个 token 的实际去向。高亮一个 token 的入选专家与门控权重，灰显其余专家，组合端标加权和。
- **图 33.02 · P2 重绘**　EP vs TP（Mermaid · graph · [L65–77](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/23-expert-parallelism.md#L65-L77) · 16 / 9.81 px）<br>
  TP 一句“切分到多 GPU”与 EP 两个卡框没有共同参照。用同一组专家与两张卡，左边按专家内矩阵切，右边按专家整体放置，标通信对象。
- **图 33.03 · P2 保留**　EP 数据流 · 两个 token 到对方的专家计算（独立 SVG · [L87](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/23-expert-parallelism.md#L87) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/sglang-expert-exchange.svg) · 5 步 · 22.78 / 11.52 px）<br>
  a 与 b 跨卡再回原位，能追踪 top-1 的往返。保留五步，为输入加原始序号，另给一个本地命中的短对照，说明无需跨卡的情况。
- **图 33.04 · P2 重绘**　负载不均问题（Mermaid · graph · [L166–176](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/23-expert-parallelism.md#L166-L176) · 16 / 16 px）<br>
  四个等大框写 100、10、50、200，负载差异不明显。共享零点画专家接收量条形图，标平均 90 和峰值 200，注明等速假设下的等待。
- **图 33.05 · P1 修改**　DeepSeek-V3 架构（Mermaid · graph · [L234–260](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/06-distributed/23-expert-parallelism.md#L234-L260) · 10.87 / 4.94 px）<br>
  共享与路由分支均指向合并，选中的专家数和加权范围不明。固定一个 token，突出必经共享支路与实际选中的路由专家，标加权结果如何相加。

<a id="p34"></a>

## 34　高级特性篇

**修订稿**　[高级特性篇](../../content/sglang/07-advanced-features/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**请求带语法、适配器或图像会改哪一步？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/_index.md#L5) 只列特性，未交代前置知识和影响位置。
- **改法**　用表对应采样候选、每行权重增量和视觉输入位置，链接基础章节。
- **验收**　能在普通链路上标出三处变化。　同读 [SGLang 文本服务的进程和状态](#p08)

<a id="p35"></a>

### 35　结构化输出

**修订稿**　[结构化输出](../../content/sglang/07-advanced-features/24-structured-output.md) · 1 张状态图

原审查 P1 · 正文 · 扩展功能

**词表里有跨多个字符的 token，怎样判断能否接在 tr 后？**

- **现状**　[L155–175](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/24-structured-output.md#L155-L175) 只走字符路径，[L188–195](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/24-structured-output.md#L188-L195) 的判断没有展示整段 token 跨状态是否合法。
- **改法**　定义小词表，把布尔值语法、可接受完整片段和采样掩码放在一起，标明与真实后端的边界。
- **验收**　tr 后可接 ue，但不能仅因首字符是 u 就放行 ux。　同读 [Detokenizer](#p13)

- **图 35.01 · P2 合并**　为什么需要结构化输出（Mermaid · graph · [L14–24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/24-structured-output.md#L14-L24) · 13.34 / 6.06 px）<br>
  从自由文本直达格式错误，把可能失败画成必然结果。用同一布尔值任务对照可解析与不合法输出，标解析失败的位置，融进约束图。
- **图 35.02 · P1 修改**　约束生成（Mermaid · graph · [L33–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/24-structured-output.md#L33-L46) · 12.61 / 5.73 px）<br>
  掩码只有一次输入，缺生成一个 token 后如何更新下一轮候选。从已选片段回连语法状态，标更新后的允许 ID 及被置为负无穷的 logits。
- **图 35.03 · P1 修改**　有限状态机 (FSM) · 用一个布尔值看约束如何变化（状态 SVG · [L155–175](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/24-structured-output.md#L155-L175) · 4 步 · 17.91 / 15.11 px）<br>
  tr 直接跳至 true，没有展示字符与词表片段如何对应。加一行候选 u、ue、ux，逐个走状态并显示掩码，标完成后可结束的条件。

<a id="p36"></a>

### 36　LoRA 支持

**修订稿**　[LoRA 支持](../../content/sglang/07-advanced-features/25-lora-support.md) · 1 张状态图

原审查 P1 · 正文 · 扩展功能

**A、C 共享同一适配器，为什么输出增量仍各自不同？**

- **现状**　[L179–187](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L179-L187) 按适配器分成两批，[L256–272](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L256-L272) 又放在一批，未说明批内限制。[L442–445](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L442-L445) 的吞吐比例缺测试条件。
- **改法**　固定三条请求，对照允许一款与两款适配器时的组批，列出每行基座结果和适配器增量。
- **验收**　A、C 共用低秩权重但分别计算自己的投影，能核对输出顺序。　同读 [ModelRunner](#p14)

- **图 36.01 · P1 修改**　什么是 LoRA（Mermaid · graph · [L16–29](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L16-L29) · 16 / 7.39 px）<br>
  图用 ΔW=AB，L249 用 x 乘 A、B 的转置，未给统一的行列约定。选定行向量约定，标 x、A、B、W 的形状和缩放系数，逐项核对与代码一致。
- **图 36.02 · P2 修改**　架构设计（Mermaid · graph · [L50–66](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L50-L66) · 15.96 / 7.26 px）<br>
  三个适配器共用一个管理器，难区分已加载集合与本批使用的集合。分两排标常驻适配器和本批 ID，画出选择关系与本批上限。
- **图 36.03 · P1 修改**　请求级别路由（Mermaid · graph · [L170–189](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L170-L189) · 15.95 / 7.25 px）<br>
  code 和 chat 被分到两批，没有说明为何不能混批。注明每批最多一种时的分流，再画允许两种时 R1、R2、R3 同批的路线。
- **图 36.04 · P2 合并**　同 LoRA 批处理（Mermaid · graph · [L220–239](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L220-L239) · 10.38 / 4.72 px）<br>
  三条同适配器请求的流程和混批图重复，缺少计算差异。与混批图使用相同三行输入，一版全部取 α，另一版中间取 β，比较基座和增量。
- **图 36.05 · P1 修改**　混合 LoRA 批处理 · 混合批里的适配器选择（状态 SVG · [L256–272](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L256-L272) · 3 步 · 17.91 / 15.11 px）<br>
  末帧只写 Δα、Δβ，容易理解为 A 和 C 加上同一个常量。给每行标 ΔWαx₁、ΔWβx₂、ΔWαx₃，并列写出叠加后的最终结果，统一矩阵方向。
- **图 36.06 · P2 重绘**　权重共享（Mermaid · graph · [L300–313](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/25-lora-support.md#L300-L313) · 16 / 11.34 px）<br>
  7B 与 10M 的等大节点看不出多加载一款的边际成本。画一份基座及按适配器递增的容量表，标精度、每款约 20 MB 和十款合计。

<a id="p37"></a>

### 37　多模态

**修订稿**　[多模态](../../content/sglang/07-advanced-features/26-multimodal.md) · 1 张状态图、1 张独立 SVG

原审查 P0 · 正文 · 扩展功能

**336×336 的 RGB 图片切成 24×24 小块，展平后到底有多少列？**

- **现状**　[L98](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L98) 转 RGB，[L123](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L123) 写 196×576，[L147](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L147) 按 C×P×P 应为 1728 列。通道信息在第一步已丢失。
- **改法**　固定同一输入和 patch 尺寸，从像素、视觉编码、投影到模板位置逐次验形，视频单独讲。
- **验收**　核对 196×1728＝3×336×336，投影前后分别列位置数和宽度。　同读 [TokenizerManager](#p11)

- **图 37.01 · P2 修改**　VLM 基本结构（Mermaid · graph · [L14–31](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L14-L31) · 10.12 / 4.6 px）<br>
  图像和文本双路汇合，没有标图像占位符与视觉特征如何对齐。在文本序列中框出图像标记，连到投影后的视觉位置，标模型规定的替换方式。
- **图 37.02 · P1 重绘**　完整流程 · 一张图片和一个问题如何拼成输入（时序 SVG · [L49–69](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L49-L69) · 4 步 · 17.92 / 13.88 px）<br>
  消息叫“视觉特征”时仍可能是像素，时间轨迹看不到具体拼接位置。改为一张顺序带，标文字前缀、视觉位置、问题后缀，旁列各阶段张量形状。
- **图 37.03 · P0 重绘**　Patch 分割（Mermaid · graph · [L117–129](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L117-L129) · 11.44 / 5.2 px）<br>
  196×576 仅计一个通道，与本页 RGB 预处理及展平公式矛盾。画 14×14 网格，放大一块三层 24×24，三个通道展平为 1728，输出 196 行。
- **图 37.04 · P2 修改**　Vision Transformer（Mermaid · graph · [L159–173](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L159-L173) · 9.13 / 4.15 px）<br>
  ViT 各步只写名称，无法区分 patch 数和特征宽度。沿用 196 行输入，标嵌入后每行的宽度，特殊位置是否另加按所选编码器说明。
- **图 37.05 · P2 修改**　投影层（Mermaid · graph · [L223–239](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L223-L239) · 10.16 / 4.62 px）<br>
  1024 到 4096 的映射只给通道宽度，易误读为视觉位置也变四倍。在投影两端分别标 N×1024 与 N×4096，单独说明是否另有空间合并。
- **图 37.06 · P2 修改**　帧采样（Mermaid · graph · [L285–301](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L285-L301) · 8.32 / 3.78 px）<br>
  采样 N 帧后直接编码，未展示视频长度怎样影响输入预算。选定总帧数、采样索引和每帧位置数，沿时间轴标采样点，再列合并前总位置。
- **图 37.07 · P1 修改**　动态分辨率（Mermaid · graph · [L498–516](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/07-advanced-features/26-multimodal.md#L498-L516) · 11.72 / 5.33 px）<br>
  仅凭宽高比选择填充或切块，缺具体处理器和分支代价。给定同一宽图画两种候选布局，标填充像素、块数和视觉位置，注明实际采用的模型策略。

<a id="p38"></a>

## 38　实战调试篇

**修订稿**　[实战调试篇](../../content/sglang/08-debugging/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**请求停住、变慢和报错分别从哪里查？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/_index.md#L5) 三个栏目名称接近，读者不易知道何时切换工具。
- **改法**　用一张入口表区分最后成功事件、耗时分布和错误信息，指向对应章节。
- **验收**　遇到 OOM 能直接找到分类诊断。　同读 [调试指南](#p39)

<a id="p39"></a>

### 39　调试指南

**修订稿**　[调试指南](../../content/sglang/08-debugging/27-debugging-guide.md) · 1 张时序图

原审查 P1 · 正文 · 排障与测量

**怎么在多个进程的日志里找到同一条请求最后一次推进？**

- **现状**　[L239–242](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/27-debugging-guide.md#L239-L242) 用方括号输出 ID，[L499](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/27-debugging-guide.md#L499) 却搜索 request_id=abc123，[L534](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/27-debugging-guide.md#L534) 对空延迟列表直接求均值。
- **改法**　统一日志格式，用同一 rid 和一段样例日志验证过滤及缺失阶段，区分自加日志与默认日志。
- **验收**　能实际匹配到同一请求，缺样本时明确报告无数据。　同读 [问题排查](#p41)

- **图 39.01 · P1 修改**　日志位置（Mermaid · graph · [L37–48](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/27-debugging-guide.md#L37-L48) · 16 / 10.62 px）<br>
  控制台、固定目录与 Prometheus 被画成默认并列出口，缺启用条件。标明示例启动方式、文件重定向和指标开关，分别给可检查的日志行与指标样本。
- **图 39.02 · P2 修改**　请求处理流程（Mermaid · graph · [L56–67](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/27-debugging-guide.md#L56-L67) · 7.72 / 3.51 px）<br>
  断点按文件排列，缺判断一条请求是否到达该处的依据。用相同 rid 标收到输入、送交调度、入批和输出的字段，注明每个断点所在进程。
- **图 39.03 · P2 合并**　进程结构（Mermaid · graph · [L137–148](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/27-debugging-guide.md#L137-L148) · 12.24 / 5.57 px）<br>
  进程结构另起一图，读者需自行将断点映射到进程。与断点图合并，按实测进程组织分泳道，保留 PID、rank 和交接消息。
- **图 39.04 · P2 删除**　常见错误类型（Mermaid · graph · [L375–384](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/27-debugging-guide.md#L375-L384) · 16 / 16 px）<br>
  五种错误标签没有判断条件，和下一篇故障分类重复。改为首条异常、最先失败进程与上下文三项取证提示，按症状直链排障页。

<a id="p40"></a>

### 40　性能分析

**修订稿**　[性能分析](../../content/sglang/08-debugging/28-profiling.md) · 1 张时间轴

原审查 P0 · 正文 · 排障与测量

**怎样判断一批推理耗时主要来自准备、设备还是通信？**

- **现状**　[L407–488](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/28-profiling.md#L407-L488) 标为“完整分析脚本”，但 [L473](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/28-profiling.md#L473)、476 所用 load_model 与 create_test_batch 均未定义或导入，传入模型参数后仍无法运行。[L242–245](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/28-profiling.md#L242-L245) 的阈值未说明适用条件。
- **改法**　补齐加载函数及运行环境或标为片段。用同批时间线对齐采样窗口，先读各段耗时，再单变量复测。
- **验收**　能指出示例中通信占 5–7 ms，解释是否与其他工作重叠。　同读 [Scheduler 怎样选择下一批请求](#p12)

- **图 40.01 · P2 修改**　工具概览（Mermaid · graph · [L14–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/28-profiling.md#L14-L32) · 16 / 10.25 px）<br>
  按 CPU、GPU、内存罗列工具，缺使用条件和输出格式。改成疑问、应采进程、工具、产物表，给等待定位和 GPU 执行各一条路径。
- **图 40.02 · P1 重绘**　火焰图分析（Mermaid · graph · [L58–74](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/28-profiling.md#L58-L74) · 16 / 8.07 px）<br>
  百分比调用树没有火焰图的宽度编码，无法由宽度比较样本。底层 main 宽 100%，上层分 60% 和 40%，再按父项分段，注明横轴不是时间。
- **图 40.03 · P1 重绘**　时间线分析 · 沿同一批标记一次时间线（时序 SVG · [L212–236](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/28-profiling.md#L212-L236) · 5 步 · 17.92 / 13.88 px）<br>
  0、2、5、7、9 ms 等距排列，无法还原耗时比例。共用毫秒轴画 CPU、GPU、通信组，标 0–2 准备、2–5 计算、5–7 通信、7–9 后续。
- **图 40.04 · P2 重绘**　常见瓶颈类型（Mermaid · graph · [L253–261](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/28-profiling.md#L253-L261) · 16 / 16 px）<br>
  把计算和带宽瓶颈各写成标签，读者缺少区分它们的证据。从耗时最长区间进入，列待核对的设备指标与可做的一项对照，注明单一利用率不能定因。
- **图 40.05 · P2 修改**　分析流程（Mermaid · graph · [L546–558](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/28-profiling.md#L546-L558) · 16 / 16 px）<br>
  流程末尾只写重复，没说明怎么判定本轮优化有效。加入同模型、同请求和同预热窗口复测，记录延迟与吞吐，退化时回到基线。

<a id="p41"></a>

### 41　问题排查

**修订稿**　[问题排查](../../content/sglang/08-debugging/29-troubleshooting.md) · 1 张 Mermaid

原审查 P1 · 正文 · 排障与测量

**为什么显存不够时有时调低静态比例，有时却调高？**

- **现状**　[L45](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/29-troubleshooting.md#L45) 与 [L77](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/29-troubleshooting.md#L77) 给相反调整方向，[L65–78](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/29-troubleshooting.md#L65-L78) 在 Python 块里写命令行参数。读者可能把槽不足和设备分配失败当成同一问题。
- **改法**　按加载、捕获、运行和 KV 准入阶段列证据、改动和验证信号，把参数放回完整 shell 命令。
- **验收**　能区分设备峰值不足和池中无空槽，并给出各自复测方式。　同读 [性能分析](#p40)

- **图 41.01 · P1 重绘**　OOM 类型（Mermaid · graph · [L14–21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/29-troubleshooting.md#L14-L21) · 16 / 15.68 px）<br>
  三种 OOM 并排摆放，读者不知道先看哪条错误。按宿主内存、设备分配失败、KV 槽不足分支，分别列日志、进程与可用槽证据。
- **图 41.02 · P1 修改**　吞吐量低（Mermaid · graph · [L101–119](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/29-troubleshooting.md#L101-L119) · 16 / 10.14 px）<br>
  GPU 利用率低直接建议增加并发，小批直接建议开启连续批处理，跳过了准入限制。先查到达率、队列、预算和可用块，再对比实际批量与设备轨迹，最后复测。
- **图 41.03 · P1 修改**　延迟高（Mermaid · graph · [L149–163](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/29-troubleshooting.md#L149-L163) · 16 / 13.86 px）<br>
  首 token 慢一律指向预填充，忽略排队与代理缓冲。拆分接收、入批、首个 ID、可见增量四个时间点，再按最大间隔跳转调度、执行或输出篇。
- **图 41.04 · P2 修改**　容灾部署（Mermaid · graph · [L513–525](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/sglang/08-debugging/29-troubleshooting.md#L513-L525) · 16 / 11.51 px）<br>
  只有负载均衡连三台服务，无法看出故障时请求怎样变化。补一台服务不可用后的健康检查和新流量去向，分开说明在途流和新请求的处理边界。
