# Mooncake 文章与配图审查

[返回修订总览](README.md) · 修订 60 页，含原 P0 8 页 · 现有 2 张 Mermaid、52 张 SVG，共 236 个 SVG 步骤。

先完成一次对象写入与读回，再区分同一请求的双端交接和后续请求的共享复用。用对象键、目标地址、传输完成三个问题串起各层。区分 FAST ’25 系统描述、v0.3.14 开源组件与引擎侧适配。

**初读顺序**　[Mooncake 能给一次请求提供什么](#p05) → [在单机写入并读回 Mooncake Store](#p07) → [同一批 KV 块的两条路径](#p14) → [Conductor 怎样为路由器查找 KV 前缀](#p15)

**深入阅读**　[Master 如何让一个缓存对象可读](#p18) → [Transfer Engine 架构](#p24) → [沿 vLLM 源码跟踪一次 prefill 交接](#p54) → [D 节点怎样接收并消费 KV](#p55)

**本栏目录**　[栏目入口](#p01) · [初学者指南](#p04) · [概述与背景](#p09) · [系统架构](#p12) · [Mooncake Store](#p16) · [Transfer Engine](#p23) · [TENT 传输运行时](#p29) · [P2P Store](#p33) · [专家并行与 Process Group](#p36) · [框架集成](#p40) · [性能与监控](#p44) · [部署运维](#p48) · [版本演进](#p51) · [从请求和块跟踪源码](#p53) · [术语索引](#p59)

**原 P0 对照**　[核心概念详解](#p06) · [技术预备知识](#p11) · [整体架构设计](#p13) · [Transfer Engine 代码调试追踪](#p28) · [P2P Store - 概述与 API 详解](#p34) · [Module 07 - IBGDA CUDA Kernel 深度解析](#p39) · [性能调优指南](#p47) · [RDMA 数据传输详细流程](#p57)

以下记录保留修订前的标题、问题与原图编号，供逐项核对。每页的“修订稿”链接打开当前正文，行号和图源回到审查时的提交。字号是旧图在桌面和手机正文栏的估算中位数，单位为 px。原图合并、改画或改成表格后不再沿用旧编号。参见[复核方法](README.md#checks)。

<a id="p01"></a>

## 01　Mooncake

**修订稿**　[Mooncake](../../content/mooncake/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**先验证传输、存储还是索引？**

- **现状**　[L8–10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/_index.md#L8-L10) 概括职责和入口，和阅读指南重复，却没交代硬件门槛。
- **改法**　用三行文字分出单机 Store、P/D 交接和缓存位置查询，给出条件与阅读入口，不另配图。
- **验收**　无 GPU 读者能找到 TCP 实验。　同读 [Mooncake 能给一次请求提供什么](#p05)

<a id="p02"></a>

### 02　Mooncake 版本说明与勘误

**修订稿**　[Mooncake 版本说明与勘误](../../content/mooncake/QUALITY_FIX_REPORT.md) · 正文与表格

原审查 P1 · 勘误 · 选学习路线

**哪些旧说法在 v0.3.14 需要纠正？**

- **现状**　[L5–10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/QUALITY_FIX_REPORT.md#L5-L10) 罗列新结论，架构篇仍把前缀树归给 Store，读者无法定位冲突。
- **改法**　将勘误改为原位置、修正内容、版本依据的表格，先同步对应正文，完成后保留历史链接。
- **验收**　点击每项都能在正文找到一致表述。　同读 [整体架构设计](#p13)

<a id="p03"></a>

### 03　Mooncake 阅读指南

**修订稿**　[Mooncake 阅读指南](../../content/mooncake/README.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**按存储、推理、性能三条路径分别能验证到哪里？**

- **现状**　[L5–11](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/README.md#L5-L11) 与栏目首页重复介绍组件，末段又切到论文容量。
- **改法**　保留任务目录，用每条路径的可观察终点替换组件复述，论文指标转概述，清单即可。
- **验收**　能区分对象读回、真实 KV 复用和容量测试。　同读 [在单机写入并读回 Mooncake Store](#p07)

<a id="p04"></a>

## 04　初学者指南

**修订稿**　[初学者指南](../../content/mooncake/00-beginner-guide/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**第一次验证单机读写要先从源码编译吗？**

- **现状**　[L11](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/_index.md#L11) 直达实验，但旁边的编译指南易被视作前置步骤。
- **改法**　用文字标明可安装 wheel 的环境与需要自行构建的情况。
- **验收**　能从单机实验独立走通两次读取。　同读 [Mooncake 能给一次请求提供什么](#p05)

<a id="p05"></a>

### 05　Mooncake 能给一次请求提供什么

**修订稿**　[Mooncake 能给一次请求提供什么](../../content/mooncake/00-beginner-guide/01-what-is-mooncake.md) · 正文与表格

原审查 P1 · 正文 · 初次运行

**同一份手册第二次被问到时，Mooncake 参与了哪一步？**

- **现状**　[L6–10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/01-what-is-mooncake.md#L6-L10) 依次介绍 TE、Store、Conductor，后两者和单次交接的关系仍靠读者拼接。
- **改法**　用一份文档、两次提问说明同请求直传和跨请求复用，补两行路径表并链接架构对照图。
- **验收**　能说出何时只要传输、何时还要持有副本。　同读 [同一批 KV 块的两条路径](#p14)

<a id="p06"></a>

### 06　核心概念详解

**修订稿**　[核心概念详解](../../content/mooncake/00-beginner-guide/02-core-concepts.md) · 2 张状态图、1 张时间轴

原审查 P0 · 正文 · 初次运行

**32K 提示需要搬多少字节，命中部分前缀还需算什么？**

- **现状**　[L61–71](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/02-core-concepts.md#L61-L71) 将 32768 个位置的 10 GiB 写成 10 GB，[L163–165](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/02-core-concepts.md#L163-L165) 同时改变协议和线速便判断能满足生产，[L300](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/02-core-concepts.md#L300) 又将命中直连解码。
- **改法**　统一每 token 327680 B，分开理论下界与实测，补 256 个位置中命中 192 个的加载与补算过程。
- **验收**　能算出 32768 个位置占 10 GiB，并指出命中 192 后仍有 64 个新位置。　同读 [Conductor 怎样为路由器查找 KV 前缀](#p15)

- **图 06.01 · P2 修改**　1.1 为什么需要 KVCache · 生成下一词时，旧 KV 留在什么位置（状态 SVG · [L18–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/02-core-concepts.md#L18-L43) · 3 步 · 17.91 / 15.11 px）<br>
  末帧的 T 同时出现在历史和本步新词，可能被数两次。用输入行、已写 KV 行和下一步输出行，明确 T 首次被采样和写入 KV 相隔一次前向。
- **图 06.02 · P1 重绘**　3.1 核心思想（Mermaid · graph · [L128–156](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/02-core-concepts.md#L128-L156) · 6.17 / 2.81 px）<br>
  聚合侧一张 GPU、分离侧四张，还将共享 Store 画成必经环节。固定相同设备总数与请求 A、B，并列聚合与分离，直传和可选共享路径分线。
- **图 06.03 · P1 修改**　5.2 存储层次（Mermaid · graph · [L224–250](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/02-core-concepts.md#L224-L250) · 6.6 / 3 px · 浅色、深色节点需查对比度）<br>
  每卡与每节点的容量、带宽混排，单向箭头看不出读回成本。容量按统一设备口径列表，回填边标链路和方向，冷层标为可选，避免硬编码浅底白字。
- **图 06.04 · P0 重绘**　概念关系总结（Mermaid · graph · [L295–313](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/02-core-concepts.md#L295-L313) · 4.75 / 2.16 px）<br>
  Cache Hit 直接去 Decode，隐去了前缀长度、真实加载和未命中部分的计算。用 [Conductor 查询语义](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/conductor-architecture-design.md)说明覆盖范围，假设外部命中 192 个位置，回填后补算 64 个，再标 D 可读。

<a id="p07"></a>

### 07　在单机写入并读回 Mooncake Store

**修订稿**　[在单机写入并读回 Mooncake Store](../../content/mooncake/00-beginner-guide/03-quick-start-tutorial.md) · 1 张时序图

原审查 P1 · 正文 · 初次运行

**第一次读回成功能证明 TCP 真搬了数据吗？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/03-quick-start-tutorial.md#L6) 容易让人以为单进程能验证网络通道，[L43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/03-quick-start-tutorial.md#L43) 才限定本地副本可能经内存复制。
- **改法**　把两次实验的证据边界提到开头，加小图并列本地读取与 writer 保持存活时零贡献 reader 的 TCP 路径。
- **验收**　能解释第二次为何设 MC_STORE_MEMCPY=0，并核对读回 13312 字节。　同读 [部署 Store 并接入推理引擎](#p49)

<a id="p08"></a>

### 08　编译与开发指南

**修订稿**　[编译与开发指南](../../content/mooncake/00-beginner-guide/04-build-and-development.md) · 正文与表格

原审查 P1 · 正文 · 初次运行

**只构建一个可调试的 Store，需要哪些依赖与开关？**

- **现状**　[L20](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/04-build-and-development.md#L20)、73 的 Go 版本看似两套要求，[L115–136](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/04-build-and-development.md#L115-L136) 的多个配置组合先于固定 tag 检出步骤，初学者不易选主线。
- **改法**　先给最小构建、产物核对和单机读写，再按 P2P、设备和 Docker 分支列可选依赖，区分最低与示例版本。
- **验收**　能找到本次编译的 Master，并判断当前 Python 加载的是哪套绑定。　同读 [在单机写入并读回 Mooncake Store](#p07)

- **图 08.01 · P1 修改**　3.3 CMake 模块依赖关系（Mermaid · graph · [L176–217](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/04-build-and-development.md#L176-L217) · 9.66 / 4.39 px）<br>
  外部库、子模块和最终产物共用箭头，难弄清生成 Master 是否需要集成模块。核对固定 tag 的 CMake target 依赖，只高亮构建 Master 所需路径，其余按开关分组。
- **图 08.02 · P2 删除**　4.4 构建流程（Mermaid · graph · [L263–285](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/00-beginner-guide/04-build-and-development.md#L263-L285) · 6.17 / 2.81 px · 浅色、深色节点需查对比度）<br>
  命令写在长边上重复构建顺序，颜色没有语义，无法直接复制使用。按安装依赖、配置、编译、验证给可复制代码块，旁注关键输出和失败定位。

<a id="p09"></a>

## 09　概述与背景

**修订稿**　[概述与背景](../../content/mooncake/01-overview/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**论文的整套系统和我能安装的包差在哪里？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/_index.md#L9) 同段引用论文及发行页，没有指向本章两个不同深度的入口。
- **改法**　用两行文字标出先读实验边界或补 KV 与网络基础，无需图。
- **验收**　能从容量数字追回论文而非安装示例。　同读 [从 Kimi 论文到当前开源组件](#p10)

<a id="p10"></a>

### 10　从 Kimi 论文到当前开源组件

**修订稿**　[从 Kimi 论文到当前开源组件](../../content/mooncake/01-overview/01-introduction.md) · 正文与表格

原审查 P1 · 正文 · 理解概念

**论文报告的容量增幅能否直接作为开源部署预期？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/01-introduction.md#L8) 给四组百分比，却把各自的基线、负载及 SLO 留给外链，读者难以比较。
- **改法**　用论文对照表分别注明回放与生产场景的基线和指标定义，另列开源组件可以独立验证的行为。
- **验收**　能说明为何两类增幅不可相加，不能据此预测单次带宽。　同读 [Mooncake 版本说明与勘误](#p02)

<a id="p11"></a>

### 11　技术预备知识

**修订稿**　[技术预备知识](../../content/mooncake/01-overview/02-prerequisites.md) · 2 张时序图、2 张状态图

原审查 P0 · 正文 · 理解概念

**一次前缀复用究竟省了多少计算，又需搬多少数据？**

- **现状**　[L99–108](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L99-L108) 与入门数表单位冲突。[L345–346](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L345-L346) 把普通单边 RDMA Read、Write 直接连到对端接收队列。[L464](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L464) 将分离与分块预填充当成互斥。
- **改法**　将 KV 计算与网络准备拆成可跳读的两节，统一二进制容量，按 [NVIDIA RDMA 手册](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf#page=21)分开单边操作与双边消息。
- **验收**　能算 4096 token 为 1.25 GiB，并在单边读图上指明数据源与本地完成位置。　同读 [RDMA Transport 实现](#p25)

- **图 11.01 · P2 合并**　2.1.1 Transformer 的 Attention 机制回顾（Mermaid · graph · [L16–25](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L16-L25) · 15.83 / 7.2 px）<br>
  Q、K、V 投影流程已在推理基础出现，未显示要跨机搬哪部分。保留 K、V 两条高亮路径接到大小估算，完整计算回链基础章节。
- **图 11.02 · P2 合并**　2.1.2 自回归生成与 KVCache（Mermaid · graph · [L60–81](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L60-L81) · 16 / 8.4 px）<br>
  预填充和解码循环以多条抽象步骤展开，与入门 KV 状态板重复。沿用 P0、P1 和 T 的位置编号，补一次跨设备交接落在哪两步之间。
- **图 11.03 · P2 保留**　2.1.4 Prefix Caching 的原理 · 两条请求的最长共同前缀（状态 SVG · [L127–152](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L127-L152) · 3 步 · 17.91 / 15.11 px）<br>
  两组四块并列清楚显示第三块分叉，足以解释连续前缀。保留逐格匹配，在图注给每块假设长度，换算命中的两块对应多少 token。
- **图 11.04 · P1 删除**　2.2.3 两阶段对比（Mermaid · graph · [L201–226](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L201-L226) · 16 / 8.13 px）<br>
  将预填充固定连到高利用率等结果，缺并发与硬件条件。用对照表列一次处理多少位置、读写哪类状态、受哪些负载条件影响。
- **图 11.05 · P2 合并**　2.2.4 为什么需要 P/D 分离（Mermaid · graph · [L238–254](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L238-L254) · 16 / 15.39 px）<br>
  耦合与分离路径又重画一次，未体现相同负载的代价。回用核心概念的等设备示意，在当前页只补一次传输占用的时间段。
- **图 11.06 · P1 修改**　2.3.1 什么是 RDMA（Mermaid · graph · [L268–283](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L268-L283) · 4.84 / 2.2 px）<br>
  按软件层数比较网络路径，容易把层数直接理解为延迟倍数。统一起止缓冲，标明适用的 TCP 示例、CPU 提交、设备搬运及远端完成边界。
- **图 11.07 · P0 重绘**　2.3.3 RDMA 核心概念（Mermaid · graph · [L331–347](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L331-L347) · 16 / 8.78 px）<br>
  普通 RDMA 写与读都指向远端 RQ，混淆内存操作与消息接收。分开画写入远端已注册区域和从远端读回，本地标发起队列、返回数据与完成事件，另注双边消息。
- **图 11.08 · P1 修改**　2.3.4 GPU Direct RDMA · 一块 GPU 内存跨节点传输（时序 SVG · [L367–387](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L367-L387) · 4 步 · 17.92 / 13.88 px）<br>
  最后一步是目标 GPU 的自环，无法辨别谁检查完成并允许消费。分开 RNIC 访问显存的数据线及连接器等待、设备同步和执行模型的控制线。
- **图 11.09 · P2 修改**　2.4.2 Continuous Batching · 每次迭代重新安排两个槽（状态 SVG · [L431–456](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/01-overview/02-prerequisites.md#L431-L456) · 3 步 · 17.91 / 15.11 px）<br>
  两个执行槽画清轮次，却未标 C 在进入前已等待。保留三轮固定列，加等待行与预算前提，区分 B 的结束和 C 在下一轮获调度。

<a id="p12"></a>

## 12　系统架构

**修订稿**　[系统架构](../../content/mooncake/02-architecture/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**路由器需要查询索引才能直传吗？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/_index.md#L9) 把两条数据路径和 Conductor 串成一种阅读顺序，选配关系未明。
- **改法**　用文字说明位置查询独立于实际搬运，给直传、存储、索引三处锚点。
- **验收**　能指出仅追踪直传时先看哪篇。　同读 [整体架构设计](#p13)

<a id="p13"></a>

### 13　整体架构设计

**修订稿**　[整体架构设计](../../content/mooncake/02-architecture/01-system-architecture.md) · 1 张时序图

原审查 P0 · 正文 · 辨认组件

**前缀匹配、对象定位、搬运字节分别归谁？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/01-system-architecture.md#L8) 写明职责，[L139–166](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/01-system-architecture.md#L139-L166) 又把前缀树归给 Store，4–64 KB 的分片范围也待核实。
- **改法**　按[前缀索引](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/conductor/conductor-architecture-design.md)和[按租户与 key 查对象](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/store/metadata-management.md#master-side-index-per-tenant-object-routes)重新分层。用同一前缀贯穿，区分论文抽象与固定版结构。
- **验收**　能追到前缀查询、按 key 查位置、按地址搬运三个独立入口。　同读 [存储架构设计](#p17)

- **图 13.01 · P1 重绘**　3.1 架构总览（Mermaid · flowchart · [L10–19](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/01-system-architecture.md#L10-L19) · 8.73 / 3.97 px）<br>
  P、D 与 Store 多条双向线混在一起，无法判断 Master 是否接收 payload。上层标查询、地址和可读性，下层并列 P→D 与持有者→读者的实际字节流。
- **图 13.02 · P1 合并**　3.2.1 分离架构的核心思想（Mermaid · graph · [L29–57](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/01-system-architecture.md#L29-L57) · 6.02 / 2.74 px · 深色节点需查对比度）<br>
  一条请求同时连向多台机器，分离侧又经单个传输框散到多个 D。统一沿用入门图，在候选中只高亮本次经过的 P1 和 D2，其他实例留灰。
- **图 13.03 · P1 合并**　3.3.1 存储层次结构（Mermaid · graph · [L108–127](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/01-system-architecture.md#L108-L127) · 15.3 / 6.96 px）<br>
  容量与带宽和初学者篇不同，缺机器配置和聚合范围。保留一处注明设备条件的层级表，本处把字节数除以指定链路速率演示理论下界。
- **图 13.04 · P0 重绘**　3.3.2 KVCache 对象模型（Mermaid · graph · [L141–157](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/01-system-architecture.md#L141-L157) · 16 / 8.75 px · 深色节点需查对比度）<br>
  通用前缀树被标成 Store 内部对象结构，掩盖索引与副本映射的分工。左侧画前缀到实例的覆盖量，右侧画对象 key 到可读副本，注明各自的查询者。
- **图 13.05 · P1 修改**　3.3.3 分片与复制策略（Mermaid · graph · [L171–191](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/01-system-architecture.md#L171-L191) · 16 / 7.61 px）<br>
  128K token 直接分为 Chunk 1 到 N，缺块、对象、传输切片的单位转换。给一条指定布局和分块的示例，先标对象字节再画两份副本，单独标 TE 可再分片。
- **图 13.06 · P2 合并**　3.4.2 架构分层（Mermaid · graph · [L206–235](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/01-system-architecture.md#L206-L235) · 6.63 / 3.02 px）<br>
  协议和引擎实现层次在下一专题会逐个展开，打断系统总览。在总图只保留 TE 的源、目标、长度和完成状态，细节链接到引擎内部。

<a id="p14"></a>

### 14　同一批 KV 块的两条路径

**修订稿**　[同一批 KV 块的两条路径](../../content/mooncake/02-architecture/02-request-lifecycle.md) · 1 张独立 SVG

原审查 P1 · 正文 · 辨认组件

**两端靠什么确认传的是同一请求，Store 如何服务后续请求？**

- **现状**　[L17](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/02-request-lifecycle.md#L17) 只说同一请求 ID。[v0.30.0 代理](https://github.com/vllm-project/vllm/blob/v0.30.0/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py#L251-L305)共用 X-Request-Id，但[连接器](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py#L1291-L1306)按 transfer ID 配对。
- **改法**　分别写明 HTTP 请求、引擎本地记录、跨端传输和 Store 对象的关联键。
- **验收**　能用 transfer ID 追到两端的块列表与传输完成结果。　同读 [vLLM 的直传与共享 Store 两种接法](#p41)

- **图 14.01 · P1 重绘**　开篇 · 同一批 KV 块的两条路径 · 同一批 KV 块的两条传输路径（独立 SVG · [L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/02-request-lifecycle.md#L8) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/mooncake-transfer.svg) · 3 步 · 23.79 / 12.04 px）<br>
  SVG 两条路径只有写端、读端与 Store 方框，没有关联标识和可消费边界。上轨标 transfer ID、目标槽及完成，底轨标对象 key、PutEnd 和后续查询，控制线与字节分开。

<a id="p15"></a>

### 15　Conductor 怎样为路由器查找 KV 前缀

**修订稿**　[Conductor 怎样为路由器查找 KV 前缀](../../content/mooncake/02-architecture/03-conductor-scheduler.md) · 1 张状态图

原审查 P1 · 正文 · 辨认组件

**四个层级返回 64、128、128、192，究竟有多少位置可复用？**

- **现状**　[L10–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/03-conductor-scheduler.md#L10-L42) 只演示单块出现与删除，[L50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/03-conductor-scheduler.md#L50) 的累计值及分层查询才是最容易误读的部分。
- **改法**　把 256-token 例子放到前面，演示逐层覆盖、模型或租户不符与事件缺口，再说路由器如何结合排队。
- **验收**　能得出最多覆盖 192，剩余 64，且知道哪些数字不能相加。　同读 [跟踪一次 Conductor 前缀查询](#p58)

- **图 15.01 · P1 重绘**　开篇 · Conductor 怎样为路由器查找 KV 前缀 · 路由器何时能查到块 B（状态 SVG · [L10–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/02-architecture/03-conductor-scheduler.md#L10-L42) · 4 步 · 17.91 / 15.11 px）<br>
  “查询结果为空”既表示查不到也用于尚未发起查询，缺真实设备状态和不同层。固定四段 token，分行画设备与索引覆盖，区分未查、查空、命中和删除事件在途。

<a id="p16"></a>

## 16　Mooncake Store

**修订稿**　[Mooncake Store](../../content/mooncake/03-mooncake-store/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**写入成功后，从 Master 还是从存储节点读出字节？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/_index.md#L9) 已指出持有者，未给出读不回时直达调试篇的入口。
- **改法**　保留现有短文，按分配失败、未就绪、读取失败给三条锚点，不补图。
- **验收**　能从副本未就绪跳到发布步骤。　同读 [Master 如何让一个缓存对象可读](#p18)

<a id="p17"></a>

### 17　存储架构设计

**修订稿**　[存储架构设计](../../content/mooncake/03-mooncake-store/01-storage-architecture.md) · 1 张时序图、1 张状态图

原审查 P1 · 正文 · 跟踪存储

**一个对象怎样占用某个 segment，又怎样变成可读副本？**

- **现状**　[L12–50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/01-storage-architecture.md#L12-L50) 组件图无客户端到持有者的数据边。[L203–398](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/01-storage-architecture.md#L203-L398) 穿插锁和分配器实现，[L543](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/01-storage-architecture.md#L543) 才出现可手算的双副本例。
- **改法**　将 8 MiB 对象与 A、B、C 段前置，沿分配、写入、发布走一遍，锁和分配细节转各自章节，补版本源码。
- **验收**　能逐项核对 B、C 余量和哪些副本已经可读。　同读 [Segment 与 Replica 管理](#p21)

- **图 17.01 · P1 重绘**　5.1 整体存储架构（Mermaid · graph · [L12–50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/01-storage-architecture.md#L12-L50) · 6.67 / 3.03 px）<br>
  唯一通往存储节点的主线从 SegmentManager 发出，读者容易认为字节经 Master 转发。给写者和读者分别画到 Master 的查询边、到持有者的载荷边，标出方向。
- **图 17.02 · P2 修改**　5.2.2 副本管理（replica.h） · 一个副本从分配到可读（状态 SVG · [L119–151](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/01-storage-architecture.md#L119-L151) · 4 步 · 17.91 / 15.11 px）<br>
  已分配和已发布区分清晰，但读者“等待”容易暗示接口会自动等待。在读者行区分尚未查询、查询未就绪、返回可读位置以及已撤销的结果。
- **图 17.03 · P2 合并**　5.3.1 Segment 层次结构（Mermaid · classDiagram · [L203–237](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/01-storage-architecture.md#L203-L237) · 7.69 / 3.5 px）<br>
  类图把互斥锁和字段挤在一起，不容易循对象找到实际内存。移入 Segment 专篇，围绕一个副本句柄画出持有者、段和分配器间的引用。
- **图 17.04 · P1 重绘**　5.4.3 CacheLib 分配器（Mermaid · graph · [L372–398](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/01-storage-architecture.md#L372-L398) · 12.69 / 5.77 px）<br>
  同一 Slab 内同时分出四种 Class 的表示需要核对所用分配器实现。按固定版本核实分配类与 slab 的关系，再放大一个实际分配单元，标有效载荷和空余。
- **图 17.05 · P2 保留**　5.5.2 随机分配策略 · 请求两份副本时怎样遍历候选（状态 SVG · [L543–568](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/01-storage-architecture.md#L543-L568) · 3 步 · 17.91 / 15.11 px）<br>
  分配前后容量变化可复算，能说明为何跳过首选段。保留 4、16、12 的初始值，将 MiB 固定标入行名，图注说明 B、C 顺序仅举例。

<a id="p18"></a>

### 18　Master 如何让一个缓存对象可读

**修订稿**　[Master 如何让一个缓存对象可读](../../content/mooncake/03-mooncake-store/02-master-service.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 跟踪存储

**写者已把字节放到目标位置，为什么读取仍可能失败？**

- **现状**　[L25–45](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/02-master-service.md#L25-L45) 在可读条件和撤销之间插入长段锁与 generation，打断一次失败的追查。
- **改法**　把 PutStart、PutEnd、PutRevoke 和读返回码并排，后置同名 key 重新发布时的并发细节。
- **验收**　能区分对象不存在、尚未就绪和实际数据读取失败。　同读 [沿 Put、Get 和驱逐三条链路调试 Store](#p22)

- **图 18.01 · P1 修改**　开篇 · Master 如何让一个缓存对象可读（Mermaid · sequenceDiagram · [L8–21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/02-master-service.md#L8-L21) · 12.17 / 5.53 px）<br>
  结尾只有读者向存储节点的读取请求，没有回传字节，写入成功也缺确认。给数据写入补完成条件，再画 PutEnd，最后由存储节点向读者回传对象。
- **图 18.02 · P2 修改**　写到一半失败，谁可以撤销 · 完成与撤销走向两个不同结局（状态 SVG · [L47–72](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/02-master-service.md#L47-L72) · 3 步 · 17.91 / 15.11 px）<br>
  A、B 的发布与撤销清楚，未展示“谁能撤销”的关键条件。增加写者 ID，插入另一个客户端尝试撤销 B 但状态不变的一步，再由原写者撤销。

<a id="p19"></a>

### 19　驱逐与高可用

**修订稿**　[驱逐与高可用](../../content/mooncake/03-mooncake-store/03-eviction-and-ha.md) · 1 张时序图、2 张状态图

原审查 P1 · 正文 · 跟踪存储

**对象消失时，怎么辨认是驱逐、持有者离线还是 Master 切换？**

- **现状**　[L121](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/03-eviction-and-ha.md#L121)、243、359 三个例子使用不同对象，领导键释放后没有重新查读的结果。
- **改法**　用同一 key 的一份与两份副本作对照，分开读租约、节点心跳和领导租约，核实当前版本的接管前提。
- **验收**　能列出每种事件后还需检查的有效副本与可读状态。　同读 [一份 KV 缓存从生成到驱逐](#p56)

- **图 19.01 · P2 修改**　7.1.2 批量驱逐算法 · 租约如何限制本轮驱逐（状态 SVG · [L121–146](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/03-eviction-and-ha.md#L121-L146) · 3 步 · 17.91 / 15.11 px）<br>
  候选、保留两行清晰，最后两块皆为候选却未说明是否已经回收。补扫描选择与实际释放后的容量变化，直观区分可回收、被选中和已删除。
- **图 19.02 · P1 修改**　7.2.2 过期客户端处理 · 持有者失联之后，索引如何变化（时序 SVG · [L243–263](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/03-eviction-and-ha.md#L243-L263) · 4 步 · 17.92 / 13.88 px）<br>
  最后箭头由 Master 指向读者，标签却写查询其余副本，发起方混淆。由读取者发起查询，回边分别显示仍有有效位置和无可用副本两种结果。
- **图 19.03 · P1 修改**　7.3.3 防止脑裂 · 两个候选 Master 竞争同一个领导键（状态 SVG · [L359–391](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/03-eviction-and-ha.md#L359-L391) · 4 步 · 17.91 / 15.11 px）<br>
  最后一帧停在竞选，没有展示新领导者取得租约及何时可以继续提供服务。补成功接管和恢复后首次有效查询，分开领导键、元数据与数据副本三层。

<a id="p20"></a>

### 20　内存分配器实现解析

**修订稿**　[内存分配器实现解析](../../content/mooncake/03-mooncake-store/04-memory-allocators.md) · 1 张状态图

原审查 P1 · 正文 · 跟踪存储

**池子里明明还有空间，为何这次分配失败？**

- **现状**　[L333–356](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/04-memory-allocators.md#L333-L356) 将 Offset 最大分配写成理论无限，决策树中的对齐要求也未说明是基址还是申请对象，易忽略可用连续区间。
- **改法**　以一段明确容量的空间演示分配、释放、再申请，核实两种分配器限制，将绝对结论改成带条件的选择。
- **验收**　能区分总空闲、最大可分配区间和内部浪费。　同读 [Segment 与 Replica 管理](#p21)

- **图 20.01 · P2 重绘**　15.2.1 初始化与配置（文本示意 · [L165–180](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/04-memory-allocators.md#L165-L180)）<br>
  头部和数据区上下分离，读者不知道哪个头描述哪块数据。按相同编号对齐 SlabHdr 与 Slab，放大一块中的已占用与空闲单元，注明地址和尺寸。
- **图 20.02 · P1 修改**　15.4.2 选择建议（Mermaid · flowchart · [L348–360](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/04-memory-allocators.md#L348-L360) · 16 / 9.92 px · 深色节点需查对比度）<br>
  大于 4MB 直接指向 Offset，却没检验该段能否满足申请。先按实际构建与分配上限筛选，再核对可用区间和对齐，补两种方式都无法分配的出口。

<a id="p21"></a>

### 21　Segment 与 Replica 管理

**修订稿**　[Segment 与 Replica 管理](../../content/mooncake/03-mooncake-store/05-segment-replica.md) · 1 张状态图

原审查 P1 · 正文 · 跟踪存储

**segment 停止接收新分配时，已有副本会怎样？**

- **现状**　[L134–166](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/05-segment-replica.md#L134-L166) 状态板只跟踪新分配，后半转向副本类型与 RPC，结尾 [L529](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/05-segment-replica.md#L529) 只列编程优点。
- **改法**　沿一份已发布副本串起挂载、查找、开始卸载和句柄失效，连接 Master 离场篇，压缩通用 RPC 细节。
- **验收**　能区分新分配被拒绝与原有对象已无可读位置。　同读 [Master 如何让一个缓存对象可读](#p18)

- **图 21.01 · P1 修改**　16.1.3 Segment 挂载流程 · 一段内存何时可以接收新分配（状态 SVG · [L134–166](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/05-segment-replica.md#L134-L166) · 4 步 · 17.91 / 15.11 px）<br>
  挂载和卸载有前后帧，缺一份旧句柄在这些时刻的状态。固定 segment S0 和对象 A，加旧副本可查性及另一个副本位置，核实每个状态切换条件。

<a id="p22"></a>

### 22　沿 Put、Get 和驱逐三条链路调试 Store

**修订稿**　[沿 Put、Get 和驱逐三条链路调试 Store](../../content/mooncake/03-mooncake-store/06-code-debug-traces.md) · 1 张时序图

原审查 P1 · 正文 · 跟踪存储

**Put、Get 失败时，断点该设在哪个进程？**

- **现状**　[L10–26](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/06-code-debug-traces.md#L10-L26) 只示范构建和调试 Master，[L60–70](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/06-code-debug-traces.md#L60-L70) 的客户端断点要求带符号的原生绑定，入门 wheel 未必满足。
- **改法**　分别列两进程的构建或加载核实办法，用一个固定 key 标出每处需观察的变量及对心跳的影响。
- **验收**　能确认断点命中的进程和共享库，并区分发布失败与搬运失败。　同读 [在单机写入并读回 Mooncake Store](#p07)

- **图 22.01 · P2 修改**　Trace 1 · 从 PutStart 到 PutEnd · 一次 Put 在哪里跨过可读边界（时序 SVG · [L34–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/03-mooncake-store/06-code-debug-traces.md#L34-L54) · 4 步 · 17.92 / 13.88 px）<br>
  图中 PutStart、写入、PutEnd 顺序可用，但描述符和完成只在图注里。补两条返回边，标断点所在进程，在写入失败处指向 PutRevoke。

<a id="p23"></a>

## 23　Transfer Engine

**修订稿**　[Transfer Engine](../../content/mooncake/04-transfer-engine/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**我应该先看经典传输接口，还是先研究 RDMA 后端？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/_index.md#L9) 给了上游接口和 TENT 链接，缺本章的快速练习入口。
- **改法**　用文字先指向 13 字节的双进程实验，再给想追踪分片和完成的读者章内路线。
- **验收**　能区分 API 验证与设备路径验证。　同读 [Transfer Engine 架构](#p24)

<a id="p24"></a>

### 24　Transfer Engine 架构

**修订稿**　[Transfer Engine 架构](../../content/mooncake/04-transfer-engine/01-architecture-overview.md) · 1 张状态图

原审查 P1 · 正文 · 传输进阶

**调用 submitTransfer 成功后，为什么还不能释放缓冲？**

- **现状**　[L65–96](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/01-architecture-overview.md#L65-L96) 给出申请和释放接口，[L188–220](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/01-architecture-overview.md#L188-L220) 却从 slice 跳到批次，缺任务级查询与资源释放。
- **改法**　先跟一个 batch 内两项任务的申请、提交、查询、释放，再讲实现选择和描述符复用。标清 C++ 接口与 Python 包装差异。
- **验收**　能说明一个任务尚未结束时哪里仍持有地址，并指出应查看哪些状态。　同读 [数据传输实现](#p26)

- **图 24.01 · P2 重绘**　8.1 整体架构（Mermaid · graph · [L10–52](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/01-architecture-overview.md#L10-L52) · 5.22 / 2.37 px）<br>
  总图像模块目录，公共入口、实现选择与每次请求的数据流难以区分。把初始化选引擎置顶，执行阶段只展开一个 transport，标提交、分片、完成回报。
- **图 24.02 · P1 修改**　8.2.2 TENT（Next Generation Transfer Engine）（Mermaid · flowchart · [L135–145](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/01-architecture-overview.md#L135-L145) · 16 / 9.27 px）<br>
  环境变量判定写成简单的是或否，邻近代码却只读 use_tent_。标注[v0.3.14 对开关值的解析](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/src/transfer_engine.cpp#L28-L33)，明确 0、false、off、no 均视为关闭。
- **图 24.03 · P1 修改**　8.3.2 传输状态 · 批次状态如何随完成事件推进（状态 SVG · [L188–220](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/01-architecture-overview.md#L188-L220) · 4 步 · 17.91 / 15.11 px）<br>
  只有两个 slice 和批次行，尚未交代属于哪一个 task。固定两个 task，显示各自成功片数与已结束任务数，区分提交返回和最终完成。
- **图 24.04 · P2 合并**　8.4.1 层次结构（Mermaid · graph · [L226–243](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/01-architecture-overview.md#L226-L243) · 15.58 / 7.09 px）<br>
  层次树用 1、2、N 三组抽象任务，与上图两个切片没有共同编号。并入批次状态板，选一项两片、一项一片，树旁跟踪同一组完成计数。
- **图 24.05 · P1 修改**　8.5.2 事件驱动完成机制（Mermaid · sequenceDiagram · [L411–432](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/01-architecture-overview.md#L411-L432) · 8.71 / 3.96 px）<br>
  任意 Work Completion 都接 markSuccess，失败和重试没有入口。先检查状态，再分成功、待重试、终止失败，标明成功片数与任务结束数的不同含义。
- **图 24.06 · P2 修改**　8.5.3 线程本地 Slice 缓存 · 一个线程如何复用 slice 描述符（状态 SVG · [L494–519](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/01-architecture-overview.md#L494-L519) · 3 步 · 17.91 / 15.11 px）<br>
  描述符 S 从槽 0 返回槽 1，未说明为何变化，容易和数据缓冲复用混淆。固定 S 的身份，单列缓存插入与取出位置，另注描述符不持有实际 KV 字节。

<a id="p25"></a>

### 25　RDMA Transport 实现

**修订稿**　[RDMA Transport 实现](../../content/mooncake/04-transfer-engine/02-rdma-transport.md) · 1 张时序图

原审查 P1 · 正文 · 传输进阶

**内存注册到底交给谁什么信息，何时可以发起访问？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/02-rdma-transport.md#L6) 直接从四级标题和 install 代码开始，[L39–81](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/02-rdma-transport.md#L39-L81) 插入排序优化，[L196](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/02-rdma-transport.md#L196) 才给注册顺序，缺最小完整例。
- **改法**　恢复标题层次，用一段内存和两张设备演示注册、取键和发布，排序及预触页放在主线后并注明条件。
- **验收**　能区分访问键、远端地址和成功发布三个条件。　同读 [RDMA 数据传输详细流程](#p57)

- **图 25.01 · P1 重绘**　9.1.1 Relaxed Ordering 优化（Mermaid · graph · [L69–81](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/02-rdma-transport.md#L69-L81) · 16 / 9.02 px）<br>
  “允许重排”直接指向“三笔并行执行”，将允许的顺序与实际性能混同。用同样三笔写展示提交顺序和可能的到达顺序，再标应用依据什么确认完成。
- **图 25.02 · P2 修改**　9.2.2 内存预触摸（Pre-Touch） · 预触页与内存注册的先后关系（时序 SVG · [L196–216](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/02-rdma-transport.md#L196-L216) · 4 步 · 17.92 / 13.88 px）<br>
  待注册区被画成动作发起方，元数据最后向自己发消息。用注册线程、CPU 页面、网卡上下文和描述表为参与者，标出可选预触页及后续取键方。

<a id="p26"></a>

### 26　数据传输实现

**修订稿**　[数据传输实现](../../content/mooncake/04-transfer-engine/03-data-transfer-impl.md) · 1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 传输进阶

**一个请求分片后为什么可能走两张网卡？**

- **现状**　[L64–125](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/03-data-transfer-impl.md#L64-L125) 每片用相同源地址和距离选最小值，[L131](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/03-data-transfer-impl.md#L131) 动画却换了 rail。[L271](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/03-data-transfer-impl.md#L271) 称接近线速，缺测试条件。
- **改法**　区分固定距离教学算法与 TENT 的动态选择，给出两片的偏移、选路输入和完成结果，删除无依据的性能承诺。
- **验收**　能解释输入不变时为何不会自然轮换，并指出换路所需的条件。　同读 [Transfer Engine 代码调试追踪](#p28)

- **图 26.01 · P1 重绘**　10.3 拓扑感知路径选择 · 同一个目标，可以沿两条 rail 到达（独立 SVG · [L131](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/03-data-transfer-impl.md#L131) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/mooncake-numa-rails.svg) · 3 步 · 23.17 / 11.72 px）<br>
  两条 rail 都标本地和远端 NIC，图中没有足以触发第二片改道的状态变化。给两端网卡编号、NUMA 距离与在途字节。静态算法保持同路，另列负载感知的反例。
- **图 26.02 · P1 修改**　10.5 Completion Queue 处理 · 完成队列如何推进一个批次（时序 SVG · [L240–260](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/03-data-transfer-impl.md#L240-L260) · 4 步 · 17.92 / 13.88 px）<br>
  正文先讲重试，图中只出现成功路径，Slice 直接更新批次。加 Task 计数与一次失败重试，标清失败尝试不重复累加有效字节。

<a id="p27"></a>

### 27　传输协议全面对比与深度解析

**修订稿**　[如何判断一次传输实际走哪条路径](../../content/mooncake/04-transfer-engine/04-transport-protocols.md) · 1 张 Mermaid

原审查 P1 · 正文 · 传输进阶

**给定两端内存位置，哪些传输后端真的可用？**

- **现状**　[L595–633](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/04-transport-protocols.md#L595-L633) 在“同机 GPU”下再问是否跨节点，且有网卡就选 RDMA，忽略构建、可达性和介质。842 行中能力表与选型建议重复。
- **改法**　先给主机关系、介质、后端能力的筛选表，再分经典 TE 与 TENT 展开证据，长协议实现移入索引。
- **验收**　能对同机 GPU、跨机 DRAM、文件读入三例排除不适用的后端。　同读 [TENT 怎样选择传输路径](#p30)

- **图 27.01 · P2 合并**　1. 概述（Mermaid · graph · [L15–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/04-transport-protocols.md#L15-L42) · 5.1 / 2.32 px）<br>
  两棵后端继承树篇幅大，只列名称，无法读出输入与输出介质。合并进能力表，用两列表示经典与 TENT 的支持情况，并附实际源码位置。
- **图 27.02 · P1 重绘**　4. 协议选择决策树（Mermaid · graph · [L595–633](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/04-transport-protocols.md#L595-L633) · 3.26 / 1.48 px · 浅色、深色节点需查对比度）<br>
  同机分支导向跨机互联，硬件存在和路径可用也混成同一判断。先分介质及主机边界，再检查是否构建、启用和可达，保留无直接通路的结果。
- **图 27.03 · P1 修改**　5. 数据路径对比（Mermaid · graph · [L641–671](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/04-transport-protocols.md#L641-L671) · 16 / 16 px）<br>
  五条不同端点的数据路径并排，API 调用和移动字节共用箭头。先对齐 DRAM 到 DRAM 的两种实现，再把设备互联与文件路径分组，区分控制和数据线。
- **图 27.04 · P2 删除**　6. 协议能力矩阵（Mermaid · graph · [L679–713](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/04-transport-protocols.md#L679-L713) · 6.23 / 2.83 px）<br>
  节点内堆满“极高”“较低”等无基准形容词，后面已有表格。保留能检索的能力表，用适用条件、观测指标与来源替代无单位性能排名。
- **图 27.05 · P2 合并**　经典 Transfer Engine 协议（文本示意 · [L791–820](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/04-transport-protocols.md#L791-L820)）<br>
  经典传输实现的目录长，读者到下一棵树才能对比同名组件。按传输基类、RDMA 上下文、端点排列经典实现和 TENT 的路径，给实际构建分支加入口标记。
- **图 27.06 · P2 合并**　TENT 新一代协议（文本示意 · [L824–842](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/04-transport-protocols.md#L824-L842)）<br>
  TENT 树中配额与 worker 都只列文件，容易沿上一套目录搜索。并入双栏路径表，标出 tent 命名空间，在 quota 和 workers 两行各补一个适合排查的问题。

<a id="p28"></a>

### 28　Transfer Engine 代码调试追踪

**修订稿**　[Transfer Engine 代码调试追踪](../../content/mooncake/04-transfer-engine/05-code-debug-traces.md) · 2 张时序图

原审查 P0 · 正文 · 传输进阶

**如何从一条写入的 batch ID 追到具体网卡和完成结果？**

- **现状**　[L37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/05-code-debug-traces.md#L37) 的 MC_IB_PCI_RELAXED_ORDERING 默认 2 与调优篇 [L116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/03-tuning-guide.md#L116) 的 0 冲突，三段追踪各自编号，难对应同一次传输。
- **改法**　按发现拓扑、注册、提交、轮询重排，按[经典 TE 配置](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/include/config.h#L222-L223)将缺省值改为 1，区分配置和硬件实际启用状态。
- **验收**　能从同一任务的路径、注册范围、完成状态判断卡在提交前还是提交后。　同读 [性能调优指南](#p47)

- **图 28.01 · P1 修改**　RDMA Write 序列图 · 一笔 RDMA 写从提交到完成（时序 SVG · [L203–227](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/05-code-debug-traces.md#L203-L227) · 5 步 · 17.92 / 13.88 px）<br>
  “查询批次状态”的箭头从引擎指向应用，与图注的查询发起者相反。增加应用到引擎的查询与状态回边，标注批次 ID、任务号和可复用缓冲的条件。
- **图 28.02 · P2 修改**　内存注册序列图 · 两张网卡注册同一段内存（时序 SVG · [L379–399](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/05-code-debug-traces.md#L379-L399) · 4 步 · 17.9 / 13.43 px）<br>
  两张网卡各自注册后直接发布，图上看不到两个上下文对应的访问键。用同一地址范围、A 与 B 两组示意键，最后展示传输路径必须匹配所选上下文。
- **图 28.03 · P2 重绘**　拓扑发现序列图（Mermaid · sequenceDiagram · [L650–691](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/04-transfer-engine/05-code-debug-traces.md#L650-L691) · 7.59 / 3.45 px）<br>
  长时序连续展开 sysfs 调用，却以返回 0 结束，读者看不到探测产物。压缩成枚举、归域、排序三步，右侧给两张网卡的示例距离矩阵和候选顺序。

<a id="p29"></a>

## 29　TENT 传输运行时

**修订稿**　[TENT 传输运行时](../../content/mooncake/05-tent/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**TENT 选 transport 和给切片选 rail 有何区别？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/_index.md#L9) 说连续两种选择，只链接设计概述和发行说明。
- **改法**　补选后端、分配链路、看完成三个文字锚点，链接到相应小节即可。
- **验收**　能判断改动的是后端还是同一后端中的一条链路。　同读 [TENT 怎样选择传输路径](#p30)

<a id="p30"></a>

### 30　TENT 怎样选择传输路径

**修订稿**　[TENT 怎样选择传输路径](../../content/mooncake/05-tent/01-design-overview.md) · 1 张时间轴

原审查 P1 · 正文 · 理解新版传输

**最近的网卡为什么不一定最早传完？**

- **现状**　[L25–33](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/01-design-overview.md#L25-L33) 引入 EWMA、在途字节和失败冷却，但没有数量例子，读者难以判断什么变化会改道。
- **改法**　补两条 rail 的时间线图，固定消息大小和拓扑，只改变排队量，对照基础与智能策略，标明教学估算。
- **验收**　能指出何时远端路径可能更早完成，并区分提交失败与完成失败。　同读 [TENT 传输后端](#p32)

<a id="p31"></a>

### 31　TENT 运行时内部机制

**修订稿**　[TENT 运行时内部机制](../../content/mooncake/05-tent/02-runtime-internals.md) · 1 张时序图、1 张状态图

原审查 P1 · 正文 · 理解新版传输

**TENT 如何管理一次分成两段的传输？**

- **现状**　[L181–201](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/02-runtime-internals.md#L181-L201) 说需要中转，[L277–297](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/02-runtime-internals.md#L277-L297) 却未说明每段完成如何影响整个任务。多段成员定义和并发原语分散主线。
- **改法**　从一项无直连请求追到代理、中转缓冲和目标，核对中途失败及释放责任，结构体放到使用处解释。
- **验收**　能指出第一段结束时哪些数据尚不可消费。　同读 [Transfer Engine 架构](#p24)

- **图 31.01 · P2 重绘**　1.1 核心数据结构（Mermaid · graph · [L16–50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/02-runtime-internals.md#L16-L50) · 3.7 / 1.68 px）<br>
  成员变量和智能指针类型塞满拓扑，难辨哪些对象跨请求复用。按运行时常驻对象、批次对象和每次暂存区分组，标选择、分配、释放的调用方。
- **图 31.02 · P1 修改**　4.1 设计原理 · 没有直连时，一次数据怎样中转（时序 SVG · [L181–201](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/02-runtime-internals.md#L181-L201) · 4 步 · 17.92 / 13.88 px）<br>
  主机缓冲同时像控制参与者和数据接收者，未画出何时可以归还。上方画代理控制，两段复制下方共用暂存区生存线，在第二段终止后标释放条件。
- **图 31.03 · P1 重绘**　6. 传输请求处理流水线 · 一个 TENT batch 怎样分给多个后端（时序 SVG · [L277–297](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/02-runtime-internals.md#L277-L297) · 4 步 · 17.92 / 13.88 px）<br>
  标题写多个后端，图里只有一个后端队列和一条完成边。给同一 batch 两个任务分别入两条可用通路，一快一慢，汇总时标出尚未结束的一项。

<a id="p32"></a>

### 32　TENT 传输后端

**修订稿**　[TENT 传输后端](../../content/mooncake/05-tent/03-transport-backends.md) · 1 张时序图

原审查 P1 · 正文 · 理解新版传输

**能力表显示支持，为什么实际仍选不到该后端？**

- **现状**　[L120–130](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/03-transport-backends.md#L120-L130) 用 GPU 列承载 Ascend 设备，[L475–492](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/03-transport-backends.md#L475-L492) 的优先级又没覆盖表中所有后端。缺固定版本、平台与构建条件的关系。
- **改法**　按具体设备类型重做能力表，对照 resolveTransport 的筛选顺序，分开编译支持、运行启用与本次匹配。
- **验收**　能用一个地址对和当前配置解释某后端被排除的原因。　同读 [传输协议全面对比与深度解析](#p27)

- **图 32.01 · P2 合并**　1.3 传输后端插件架构（Mermaid · graph · [L70–114](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/03-transport-backends.md#L70-L114) · 3.66 / 1.66 px）<br>
  插件树重复各后端名称，与能力矩阵需两处维护。主图只保留统一接口、能力检查、选中后端和调用结果，后端名单放到一种表格里。
- **图 32.02 · P1 修改**　3.5 Workers -- 传输工作线程（Mermaid · sequenceDiagram · [L203–242](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/05-tent/03-transport-backends.md#L203-L242) · 7.43 / 3.38 px）<br>
  六个参与者中配额申请、投递、成功释放都画出，失败只写 retry or mark failed。核实失败调用路径，分开重试与终止，并追踪同一 slice 的资源、计数和完成状态。

<a id="p33"></a>

## 33　P2P Store

**修订稿**　[P2P Store](../../content/mooncake/06-p2p-store/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**分发模型权重与跨请求复用 KV 应找同一个 Store 吗？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/_index.md#L9) 给出组件区别，实际入口仍只有上游设计。
- **改法**　把 Go 的 P2P Store 与 Python 的 Mooncake Store 用两行表对照，分别链接本地示例。
- **验收**　能按数据对象与运行条件选择正确教程。　同读 [P2P Store - 概述与 API 详解](#p34)

<a id="p34"></a>

### 34　P2P Store - 概述与 API 详解

**修订稿**　[P2P Store 如何分发一份模型检查点](../../content/mooncake/06-p2p-store/01-overview-and-api.md) · 1 张时序图、1 张状态图

原审查 P0 · 正文 · 跟踪权重分发

**训练端登记两段缓冲，推理端可以按总长度一次接收吗？**

- **现状**　[L473–497](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/01-overview-and-api.md#L473-L497) 注册模型与优化器两段，却只传一个总长度给 GetReplica。[v0.3.14 布局检查](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-p2p-store/src/p2pstore/core.go#L381-L402)会拒绝这种参数。[L480](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/01-overview-and-api.md#L480) 等待拉取也只是注释。
- **改法**　按名称查对象并逐段匹配 SizeList，读取成功后再通知发布者注销。
- **验收**　能说明两段合为一段为何返回 ErrInvalidArgument，覆盖正常拉取和失败处理。　同读 [P2P Store - 实现原理深度分析](#p35)

- **图 34.01 · P1 重绘**　1.2 与传统方案的对比（文本示意 · [L26–37](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/01-overview-and-api.md#L26-L37)）<br>
  示意直接写带宽线性扩展，没有说明并发、链路和副本准备时间。用相同三个读者按轮次画中心分发与新增来源，比较源节点实际送出多少字节。
- **图 34.02 · P2 修改**　2.2 架构全景图（Mermaid · graph · [L60–105](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/01-overview-and-api.md#L60-L105) · 5.05 / 2.3 px）<br>
  训练端和多个推理端反复展开相同内部组件，数据来源切换不突出。缩成一名初始发布者、两名读者和目录，区分元数据查询与真实分片移动。
- **图 34.03 · P1 修改**　3.2 典型工作流 · 一个模型对象如何从训练端到推理端（时序 SVG · [L135–155](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/01-overview-and-api.md#L135-L155) · 4 步 · 17.92 / 13.88 px）<br>
  结束于推理端收到数据，训练端没有收到允许注销的信号。加校验、注册新来源和应用层确认，再由原发布者撤销，注明额外协调由谁实现。

<a id="p35"></a>

### 35　P2P Store - 实现原理深度分析

**修订稿**　[P2P Store 怎样处理拉取期间的目录变化](../../content/mooncake/06-p2p-store/02-implementation-analysis.md) · 2 张状态图

原审查 P1 · 正文 · 跟踪权重分发

**拉取期间目录变了，哪些分片还可以使用？**

- **现状**　[L733–749](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/02-implementation-analysis.md#L733-L749) 忽略目录读取与搬运错误，版本未变就跳出，无法证明字节完整。[L828](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/02-implementation-analysis.md#L828) 的三个分片没有独立进度。
- **改法**　对照 [GetReplica](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-p2p-store/src/p2pstore/core.go#L426-L478)展示失败返回、重新获取元数据、必要时撤销注册和重试。
- **验收**　能分别判断传输失败、版本只增加来源和原来源消失三种情形。　同读 [P2P Store - 概述与 API 详解](#p34)

- **图 35.01 · P2 修改**　1.1 P2PStore 结构体（Mermaid · graph · [L26–42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/02-implementation-analysis.md#L26-L42) · 6.72 / 3.06 px）<br>
  内部结构图未区分进程内 Catalog 和远端共享目录的可见范围。用进程边界包住本地注册与缓存，把共享版本记录和真正的数据源画在外侧。
- **图 35.02 · P2 修改**　1.2 数据分片策略（文本示意 · [L63–71](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/02-implementation-analysis.md#L63-L71)）<br>
  第二段 64 与 36 MB 画得同宽，实际地址和分片号不易对应。让每行从各自基址重新计偏移，第一段标 0、64、128，第二段标 0、64，按比例画 36 MB 尾片。
- **图 35.03 · P2 保留**　2.2 元数据操作与乐观并发控制 · 两个发布方碰到同一次目录修改（状态 SVG · [L271–296](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/02-implementation-analysis.md#L271-L296) · 3 步 · 17.91 / 15.11 px）<br>
  两个发布者读 v7、A 写入后 B 失败并重读，有清楚的并发反例。保留三行对比，图注说明 v8 是示意修订值，并写出 B 重读后需保留 A 的变更。
- **图 35.04 · P1 修改**　4.2 内存注册流程 · 发布者何时可以释放已注册内存（时序 SVG · [L529–549](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/02-implementation-analysis.md#L529-L549) · 4 步 · 17.92 / 13.88 px）<br>
  “结束访问”由传输引擎发给 Store 就结束了，应用何时可释放仍不明确。加在途访问数和本地注册引用数，分别核实最后一次注销与应用回收的前提。
- **图 35.05 · P1 重绘**　6.4 完整的数据流转路径 · 三个 shard 在哪里汇合（时序 SVG · [L828–852](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/06-p2p-store/02-implementation-analysis.md#L828-L852) · 5 步 · 17.92 / 13.88 px）<br>
  标题问三个 shard 在哪汇合，图中却只有一条提供数据的边。给三片独立的源、目的偏移和完成时间，最后一片成功后再做目录复核与发布。

<a id="p36"></a>

## 36　专家并行与 Process Group

**修订稿**　[专家并行与 Process Group](../../content/mooncake/07-expert-parallelism/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**MoE 通信、PyTorch 进程组和 KV 传输有什么关系？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/_index.md#L9) 同时提 EP、PG、NCCL 和版本变化，缺三篇的阅读先后。
- **改法**　按 token 分发、通用集合操作、设备侧实现分列调用者与入口，短表即可。
- **验收**　能按调用 API 区分该读哪条路径。　同读 [Module 07 - Expert Parallelism 概览](#p37)

<a id="p37"></a>

### 37　Module 07 - Expert Parallelism 概览

**修订稿**　[专家并行如何分发与收回 token](../../content/mooncake/07-expert-parallelism/01-overview.md) · 2 张状态图

原审查 P1 · 正文 · 分布式通信进阶

**一个 token 被分给两个专家，如何发出并收回？**

- **现状**　[L14–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/01-overview.md#L14-L40) 先给单线流程，再笼统断言其他方案不能重叠且失败必然死锁。[L50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/01-overview.md#L50) 的完全兼容缺版本和接口范围。
- **改法**　以两个 rank、两个专家和已知权重演示分发与归并，补通信量和故障条件，将兼容结论限定到核对过的接口。
- **验收**　能手算一次 Top-2 归并，并说明丢失一个专家的影响需要结合恢复策略。　同读 SGLang · [专家并行](04-sglang.md#p33)

- **图 37.01 · P2 重绘**　1.1 Mixture of Experts (MoE) 基础（文本示意 · [L14–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/01-overview.md#L14-L16)）<br>
  单行箭头看不到 Top-K 会从一个 token 分出多份输入。画一个 token 两条分支，对应两个专家输出和权重，在原位置汇合。
- **图 37.02 · P1 修改**　2.1 架构总览（Mermaid · graph · [L52–80](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/01-overview.md#L52-L80) · 8.15 / 3.71 px）<br>
  EP Buffer 与进程组 Backend 共用三层框，容易把两条入口当作先后依赖。分两列画 dispatch/combine 与 c10d，标各自选择的通信实现和适用构建。
- **图 37.03 · P1 修改**　4.3 故障恢复流程 · 专家并行组怎样补回失效的 rank（状态 SVG · [L167–192](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/01-overview.md#L167-L192) · 3 步 · 17.91 / 15.11 px）<br>
  成员 B 停用后直接换成 D 启用，缺恢复与同步的中间状态。加入替代进程已加入但尚不可参与的一帧，标记何时恢复 rank 1 的可用性。

<a id="p38"></a>

### 38　Module 07 - MooncakeBackend 深度解析

**修订稿**　[MooncakeBackend 中的张量与异步工作](../../content/mooncake/07-expert-parallelism/02-mooncake-backend.md) · 1 张时序图

原审查 P1 · 正文 · 分布式通信进阶

**PyTorch 的 send 和集合操作分别由谁推进，何时能重用张量？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/02-mooncake-backend.md#L8) 概称可替代 NCCL 和 Gloo，[L76](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/02-mooncake-backend.md#L76) 又引用 mooncake-ep 路径，与栏目勘误所述 mooncake-pg 有出入。
- **改法**　改链到 [v0.3.14 的 PG 绑定](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-pg/torch/src/mooncake_backend.cpp#L299-L320)，核对支持的操作，选一个集合调用与一对 send/recv 展示工作句柄和缓冲寿命。
- **验收**　能从一次异步调用追到 Work 完成，知道哪些能力仍待验证。　同读 [Transfer Engine 架构](#p24)

- **图 38.01 · P1 修改**　1.2 类继承关系（文本示意 · [L19–27](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/02-mooncake-backend.md#L19-L27)）<br>
  层级树混合接口继承和内部调用，读者可能把三个组件看成子类。上方仅用一条继承线连 c10d 与后端，下方分集合操作和点对点两条带动词的调用线，注明传输执行者。
- **图 38.02 · P1 修改**　2.1 整体组件关系（Mermaid · graph · [L33–69](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/02-mooncake-backend.md#L33-L69) · 7.85 / 3.57 px）<br>
  所有操作汇入 Backend 后再分叉，难以判断某个 API 走哪个线程。用同一组 rank 分色跟踪 all_reduce 和 send 两路，分开 Store 协调与 TE 的数据路径。
- **图 38.03 · P1 修改**　4.1 异步 P2P 架构 · PyTorch 的异步 P2P 工作何时结束（时序 SVG · [L195–215](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/02-mooncake-backend.md#L195-L215) · 4 步 · 17.92 / 13.88 px）<br>
  发送队列到工作线程后直接传输，序列号和接收槽的匹配藏在正文。补对端公布可写槽、发送端核对序列号及 Work 状态变化，标出最早重用条件。

<a id="p39"></a>

### 39　Module 07 - IBGDA CUDA Kernel 深度解析

**修订稿**　[GPU 怎样发出专家消息并合并结果](../../content/mooncake/07-expert-parallelism/03-ibgda-kernel.md) · 1 张时序图、1 张状态图

原审查 P0 · 正文 · 分布式通信进阶

**BF16 与 FP8 的一条 dispatch 消息各占多少字节？**

- **现状**　[L116–123](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L116-L123) 把两种 hidden 载荷都标为 kHidden 字节，[L128–130](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L128-L130) 的 BF16 实际乘以元素大小。[L724](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L724) 说约两轮拷完却没给展开系数。
- **改法**　依据 [v0.3.14 dispatch 布局](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-ep/include/mooncake_ep_dispatch.cuh#L141-L153)分别复算两种格式，再追踪写入与归并。
- **验收**　hidden=7168 时，BF16 数据区为 14336 B，FP8 为 7168 B 且另计尺度。　同读 [Module 07 - Expert Parallelism 概览](#p37)

- **图 39.01 · P2 合并**　1.1 什么是 IBGDA（文本示意 · [L14–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L14-L16)）<br>
  CPU 提交链与下一段 GPU 链分开，只靠替换单词看差异。上下两行共用构造、通知、执行、完成、轮询五列，标每步执行主体。
- **图 39.02 · P2 合并**　1.1 什么是 IBGDA（文本示意 · [L20–22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L20-L22)）<br>
  GPU 发起的字符图没有标出网卡仍负责哪些工作。在共用对照图固定网卡执行与写回两列，高亮由 CPU 迁到 GPU 的部分。
- **图 39.03 · P1 重绘**　2.1 Kernel 线程模型（Mermaid · graph · [L64–96](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L64-L96) · 8.34 / 3.79 px）<br>
  图中每个 SM 展开两组，附近算例使用八组，还需区分逻辑线程块与物理 SM。根据实际索引画一个逻辑块的八组编号，展开一组四个 warp，标示例映射假设。
- **图 39.04 · P0 重绘**　2.2 消息格式（文本示意 · [L116–123](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L116-L123)）<br>
  等宽三栏同时标 BF16 和 FP8 为 kHidden 字节，违背紧随的尺寸公式。按字节偏移分别画两条消息，标 16 B 头、两种数据宽度和仅 FP8 的尺度尾部。
- **图 39.05 · P1 重绘**　5.2 GPU 内存池布局（Mermaid · graph · [L433–464](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L433-L464) · 5.26 / 2.39 px）<br>
  双缓冲和控制区都是独立方框，读不出切换时谁仍在访问旧区。两行标 Buffer 0、1 的读写轮次，展开一个区域的信号和数据范围，控制元数据另列。
- **图 39.06 · P1 修改**　7. 低延迟 Dispatch/Combine 完整流程 · MoE token 发送出去又如何回来（时序 SVG · [L684–704](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/07-expert-parallelism/03-ibgda-kernel.md#L684-L704) · 4 步 · 17.92 / 13.88 px）<br>
  单一专家回程未体现多路结果的源位置与权重。沿用 Top-2 样例让两个 rank 乱序返回，用 src_token_idx 放回同一行再按权重合并。

<a id="p40"></a>

## 40　框架集成

**修订稿**　[框架集成](../../content/mooncake/08-integration/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**选好框架后怎样决定直传还是共享池？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/08-integration/_index.md#L9) 先按需求解释，链接只按框架给出，缺独立 Python 验证入口。
- **改法**　用需求与框架组成二乘二导航表，另给一个不加载模型的读写入口。
- **验收**　能直接定位所需 connector 或 HiCache 配置。　同读 [同一批 KV 块的两条路径](#p14)

<a id="p41"></a>

### 41　vLLM 的直传与共享 Store 两种接法

**修订稿**　[vLLM 的直传与共享 Store 两种接法](../../content/mooncake/08-integration/01-vllm-integration.md) · 正文与表格

原审查 P1 · 正文 · 接入推理引擎

**如何确认 vLLM 真从另一实例拿到 KV，而非本地重算？**

- **现状**　[L23–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/08-integration/01-vllm-integration.md#L23-L40) 启动代理后未给实际请求，Store 使用未展示的配置文件，缺两端记录应对齐哪些字段。
- **改法**　给两条最小验证路线与配置引用。配对照表列直传的 transfer ID、源目标块和共享池的前缀命中、实际读量。
- **验收**　能用一条请求核对直传，再用两个不同实例验证 Store，排除本地热缓存。　同读 [沿 vLLM 源码跟踪一次 prefill 交接](#p54)

<a id="p42"></a>

### 42　SGLang 的 P/D 传输与 HiCache L3

**修订稿**　[SGLang 的 P/D 传输与 HiCache L3](../../content/mooncake/08-integration/02-sglang-integration.md) · 1 张时序图

原审查 P1 · 正文 · 接入推理引擎

**SGLang 的一次热请求到底命中 GPU、主存还是外部池？**

- **现状**　[L8–13](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/08-integration/02-sglang-integration.md#L8-L13) 同时承诺直传与 `L3`，[L48–63](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/08-integration/02-sglang-integration.md#L48-L63) 只展示启用 `L3`，缺独立区分层级的方法。
- **改法**　补直传的入口参数和关联证据，另用同实例与换实例两轮请求说明如何核对各层读取量。
- **验收**　能从加载记录区分本地命中与实际外部回填。　同读 SGLang · [RadixAttention 如何复用共同前缀](04-sglang.md#p17)

- **图 42.01 · P1 重绘**　开篇 · SGLang 的 P/D 传输与 HiCache L3（Mermaid · graph · [L15–46](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/08-integration/02-sglang-integration.md#L15-L46) · 6.91 / 3.14 px）<br>
  三组相似实例只画 GPU 到主机的写回，外部命中后如何进 GPU 没有回边。简化成写实例与读实例，逐段画 L1→L2→L3 及另一侧反向回填，在 L1 标可消费。

<a id="p43"></a>

### 43　Python API 的对象、地址与生命周期

**修订稿**　[Python API 的对象、地址与生命周期](../../content/mooncake/08-integration/03-python-api-overview.md) · 1 张时序图

原审查 P1 · 正文 · 接入推理引擎

**同样是 13 字节，Store 读和 TE 裸写需要交换什么？**

- **现状**　[L57–85](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/08-integration/03-python-api-overview.md#L57-L85) 一段里讲地址、同步返回、异步状态和超时，初学者容易把两处 0 理解成同一结果。
- **改法**　把已验证的父子进程例子前置，列表区分同步成功、异步在途、终止和可释放，Conductor 查询回链索引篇。
- **验收**　能说明何时 0 表示成功、何时仍要等，并指出谁持有两个缓冲。　同读 [在单机写入并读回 Mooncake Store](#p07)

- **图 43.01 · P2 修改**　沿裸传输接口检查生命周期 · 两个独立进程怎样交接一次远端写入（时序 SVG · [L59–83](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/08-integration/03-python-api-overview.md#L59-L83) · 5 步 · 17.92 / 13.88 px）<br>
  图用抽象控制通道，代码实际靠进程参数和退出通知，数据未画到目的地。标出 D 传端点和地址给 P、TE 写入 D 的 13 字节以及子进程正常退出后的校验。

<a id="p44"></a>

## 44　性能与监控

**修订稿**　[性能与监控](../../content/mooncake/09-performance/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**应该用什么实验判断读缓存变快了？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/_index.md#L9) 提供两种上游报告，未指向本地基准、监控和调优的前后关系。
- **改法**　给链路、对象、端到端三种测量列指标与入口表，标明不能直接互换的单位。
- **验收**　能区分 GB/s、对象命中与首 token 延迟。　同读 [性能基准测试与调优](#p45)

<a id="p45"></a>

### 45　性能基准测试与调优

**修订稿**　[性能基准测试与调优](../../content/mooncake/09-performance/01-benchmarking.md) · 1 张时间轴

原审查 P1 · 正文 · 测量与调优

**一轮测试的带宽和平均延迟是怎样算出来的？**

- **现状**　[L169–175](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/01-benchmarking.md#L169-L175) 打印六列，[L204](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/01-benchmarking.md#L204) 示例有七列。[v0.3.14 工具](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/benchmark/utils.cpp#L317-L358)实际有八列，包括 Avg Inst GB/s 和 Avg Tx。
- **改法**　先固定一组线程数、块长和批量，用实际工具输出复算一行，另列上游端到端报告的环境，调参移入下一专题。
- **验收**　输出列可与代码逐一对应，能从完成字节和计时区间复算 GB/s。　同读 [监控与可观测性](#p46)

- **图 45.01 · P2 合并**　11.1.1 测试架构设计（Mermaid · classDiagram · [L12–76](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/01-benchmarking.md#L12-L76) · 7.85 / 3.57 px）<br>
  大篇幅展开测试类成员，无法从类名判断应该启动哪两个进程。把实现细节移至源码索引，主图只留目标端、发起端、缓冲注册与计时循环。
- **图 45.02 · P1 重绘**　11.1.3 Benchmark 工作流程 · 一次带宽测试在哪两个时刻计时（时序 SVG · [L108–128](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/01-benchmarking.md#L108-L128) · 4 步 · 17.92 / 13.88 px）<br>
  标题问哪两个时刻计时，图里只有连接、运行、等待和计算，没有起止标记。核实测试循环后画出 t0 与 t1，标准备、在途、完成字节和计入分母的时长。
- **图 45.03 · P1 修改**　11.2.2 线程绑定策略 · 绑定线程如何改变 NUMA 访问位置（状态 SVG · [L312–337](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/01-benchmarking.md#L312-L337) · 3 步 · 17.91 / 15.11 px）<br>
  标题说绑定线程，三帧中线程所在域保持不变，实际变的是缓冲位置。改为“缓冲放置对访问距离的影响”，固定线程和网卡，画出两次分配的跨域路径。
- **图 45.04 · P2 修改**　11.4.2 Slice 大小调优（Mermaid · graph · [L498–516](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/01-benchmarking.md#L498-L516) · 13.82 / 6.29 px）<br>
  大小两组切片只列优缺点，看不到同一笔数据产生多少工作请求。固定一笔 1 MiB 的示例，按 16 与 64 KiB 切分，标 64 与 16 片及比较前提。
- **图 45.05 · P1 删除**　11.4.4 批处理大小调优（Mermaid · graph · [L540–557](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/01-benchmarking.md#L540-L557) · 10.75 / 4.89 px）<br>
  batch 为 1 直接标最低延迟，未定义是单笔、整批还是排队后的延迟。用固定块大小下各批量的实测表替代，标线程数、延迟口径与吞吐，无数据时只列测法。

<a id="p46"></a>

### 46　监控与可观测性

**修订稿**　[监控与可观测性](../../content/mooncake/09-performance/02-monitoring.md) · 1 张时序图

原审查 P1 · 正文 · 测量与调优

**P99 报警对应哪个进程、哪类操作和多长窗口？**

- **现状**　[L275–277](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/02-monitoring.md#L275-L277) 的指标单位为微秒，[L359](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/02-monitoring.md#L359) 面板缺单位，[L405–412](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/02-monitoring.md#L405-L412) 的 10000 又以 10 ms 解释。多实例统计范围未交代。
- **改法**　拿一条 Get 贯穿采集、导出、查询和告警，明确每实例或合并统计，核对指标名、标签和采集方式。
- **验收**　能从样本解释告警阈值，面板与告警窗口、单位和实例范围一致。　同读 [性能调优指南](#p47)

- **图 46.01 · P2 重绘**　12.1.3 指标体系全景（Mermaid · graph · [L151–188](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/02-monitoring.md#L151-L188) · 2.91 / 1.32 px）<br>
  指标名按组件堆叠，难追查某个读请求到底更新哪个计数器。沿 Get 查位置、传字节、结束计时，旁列各步指标、类型、单位和采集方。
- **图 46.02 · P1 修改**　12.3.3 监控架构（Mermaid · graph · [L428–453](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/02-monitoring.md#L428-L453) · 14.58 / 6.63 px · 深色节点需查对比度）<br>
  Master 标 /metrics、Client 直接标 Push，未说明是否有接收端或适用配置。核实固定版本暴露方式，区分抓取请求与样本返回，标出从数据源到告警规则的方向。

<a id="p47"></a>

### 47　性能调优指南

**修订稿**　[性能调优指南](../../content/mooncake/09-performance/03-tuning-guide.md) · 1 张状态图

原审查 P0 · 正文 · 测量与调优

**遇到传输尾延迟升高，先改哪个参数，如何判断有效？**

- **现状**　[L12–76](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/03-tuning-guide.md#L12-L76) 大图把多个参数连向同一指标，[L116](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/03-tuning-guide.md#L116) 写默认 0，[v0.3.14 经典 TE](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-transfer-engine/include/config.h#L222-L223)配置默认 1，[L245](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/03-tuning-guide.md#L245) 给 20%–50% 增益但缺基准。
- **改法**　分经典 TE 与 TENT 列配置来源，按症状给基线、单变量试验、指标和撤回条件，删无来源的增益范围。
- **验收**　能在相同消息量和拓扑下验证一项调整，说明带宽变化是否伴随 CPU 或尾延迟退化。　同读 [Transfer Engine 代码调试追踪](#p28)

- **图 47.01 · P1 重绘**　12.3 调优参数影响关系（Mermaid · flowchart · [L12–76](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/09-performance/03-tuning-guide.md#L12-L76) · 12.54 / 5.7 px）<br>
  网卡、分片与 QP 等大量箭头直接指向吞吐或延迟，缺少中间可检验的原因。只展开一个分片大小变化，串联片数、提交开销、在途量和观测指标，其余按症状查表。

<a id="p48"></a>

## 48　部署运维

**修订稿**　[部署运维](../../content/mooncake/10-deployment/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**什么条件下可以把单机示例搬到两台机器？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/10-deployment/_index.md#L5) 称生产部署，[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/10-deployment/_index.md#L9) 实际从 Store 控制面和单次读写起步，读者易高估覆盖范围。
- **改法**　用三行文字列已验证的同机 TCP、跨机待测项和引擎接入入口，不另配图。
- **验收**　能说出本章未验证物理链路与故障恢复。　同读 [部署 Store 并接入推理引擎](#p49)

<a id="p49"></a>

### 49　部署 Store 并接入推理引擎

**修订稿**　[部署 Store 并接入推理引擎](../../content/mooncake/10-deployment/01-deployment-guide.md) · 1 张时序图

原审查 P1 · 正文 · 部署服务

**Master 健康、HTTP GET 成功，是否意味着其他进程也能取到副本？**

- **现状**　[L31–58](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/10-deployment/01-deployment-guide.md#L31-L58) 已有可用的 13 字节实验，[L62](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/10-deployment/01-deployment-guide.md#L62) 却同时列三个实验进程与 HTTP 客户端，观察路径需要来回对照。
- **改法**　在命令前列进程、终端、端口与持有对象，分开 HTTP 本地读、独立 reader 读和跨机扩展的证据。
- **验收**　能解释哪个进程必须保持在线，哪次读取验证跨进程 TCP。　同读 [在单机写入并读回 Mooncake Store](#p07)

- **图 49.01 · P1 修改**　三个进程怎样连起来（Mermaid · flowchart · [L62–68](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/10-deployment/01-deployment-guide.md#L62-L68) · 9.98 / 4.54 px）<br>
  读者到服务的边是读取请求方向，实际字节反向返回，且临时 HTTP 工具和实验进程同形。标 50051、8081、9003 的用途，另画持有者返回 13 字节，区分控制与载荷。

<a id="p50"></a>

### 50　配置分别由谁读取

**修订稿**　[配置分别由谁读取](../../content/mooncake/10-deployment/02-configuration-reference.md) · 正文与表格

原审查 P1 · 正文 · 部署服务

**同一个配置字段填到哪里才会生效？**

- **现状**　[L8](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/10-deployment/02-configuration-reference.md#L8) 称三类端口，[L10–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/10-deployment/02-configuration-reference.md#L10-L16) 列了五个监听入口。[L37–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/10-deployment/02-configuration-reference.md#L37-L43) 又涉及不同解析器，容易把 Python 服务配置直接套给 vLLM。
- **改法**　按进程和 connector 分表，给同一地址在 setup、JSON、环境变量中的字段映射，补优先级例子，表格足够。
- **验收**　能解释零贡献 reader 与 embedded rank 的容量要求为何不同。　同读 [部署 Store 并接入推理引擎](#p49)

<a id="p51"></a>

## 51　版本演进

**修订稿**　[v0.3.14 的存储与传输取舍](../../content/mooncake/11-summary/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**这章是版本迁移指南还是一次设计回顾？**

- **现状**　[L2](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/11-summary/_index.md#L2)、3、6 分别称版本演进、总结与展望和未来方向，正文聚焦一个版本。
- **改法**　统一为 v0.3.14 取舍回顾，用短文说明适用问题即可。
- **验收**　侧栏、页面标题和摘要对内容的预期一致。　同读 [从 v0.3.14 回看存储和传输的取舍](#p52)

<a id="p52"></a>

### 52　从 v0.3.14 回看存储和传输的取舍

**修订稿**　[从 v0.3.14 回看存储和传输的取舍](../../content/mooncake/11-summary/01-summary-and-future.md) · 1 张时间轴

原审查 P1 · 正文 · 串联全流程

**缓存有命中时，什么时候仍然值得重算？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/11-summary/01-summary-and-future.md#L6) 提出存储和重算取舍，[L10–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/11-summary/01-summary-and-future.md#L10-L14) 归纳了三项能力却没有回到同一请求比较成本。
- **改法**　用一张时间线图对比重算、读回与部分重叠，标明假设，不用论文容量增幅替代本地耗时。
- **验收**　能解释预取已经发起但模型仍需等待 SSD 的条件。　同读 [从 Kimi 论文到当前开源组件](#p10)

<a id="p53"></a>

## 53　从请求和块跟踪源码

**修订稿**　[从请求和块跟踪源码](../../content/mooncake/12-code-walkthrough/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**固定版源码走读从哪个仓库开始？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/_index.md#L9) 区分 vLLM 与 Mooncake，但没有给出 RDMA 示例的位置和阅读条件。
- **改法**　用小表列仓库、tag、追踪对象与是否需要真机，各篇可独立进入。
- **验收**　能正确选出 P/D 代码和 Store 代码的版本。　同读 [同一批 KV 块的两条路径](#p14)

<a id="p54"></a>

### 54　沿 vLLM 源码跟踪一次 prefill 交接

**修订稿**　[沿 vLLM 源码跟踪一次 prefill 交接](../../content/mooncake/12-code-walkthrough/01-prefill-request-trace.md) · 1 张时序图

原审查 P1 · 正文 · 调试源码

**D 的目标地址先到时，P 依靠什么决定可以写？**

- **现状**　[L16–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/01-prefill-request-trace.md#L16-L40) 只画 P 先留源块，[L42](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/01-prefill-request-trace.md#L42) 才说明控制消息可交换。读者容易把先后顺序当作传输条件。
- **改法**　按[接收目标描述](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py#L1291-L1306)与[源块就绪](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py#L2098-L2118)两条路径说明汇合条件，把 ready、源块登记和延迟释放映射到函数表。
- **验收**　能分别说出源先到与目标先到时等待什么，以及 P 何时可归还块。　同读 [D 节点怎样接收并消费 KV](#p55)

- **图 54.01 · P1 重绘**　从 HTTP 请求跟进 P · 同一条交接从 HTTP 请求走到源块（时序 SVG · [L16–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/01-prefill-request-trace.md#L16-L40) · 5 步 · 17.92 / 13.88 px）<br>
  代理没有发往 D 的分支，箭头顺序还暗示 D 必须等 P 算完。画代理并发发给两端，源 7、11、12 与目标 31、32 汇合后才写，完成报告独立回到调度器。

<a id="p55"></a>

### 55　D 节点怎样接收并消费 KV

**修订稿**　[D 节点怎样接收并消费 KV](../../content/mooncake/12-code-walkthrough/02-decode-request-trace.md) · 1 张独立 SVG

原审查 P1 · 正文 · 调试源码

**D 已命中 16 个位置后还要搬几块，何时才可消费？**

- **现状**　[L25–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/02-decode-request-trace.md#L25-L39) 给连续与不连续两例，[L43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/02-decode-request-trace.md#L43) 仅画成功路径，[L45](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/02-decode-request-trace.md#L45) 又说明接收失败也可能解除等待，读者易把结束与成功混同。
- **改法**　保留手算地址例，用对照行展示目标 31、34 不可合并，再把完成集合与错误块检查列为两个判据。
- **验收**　能算出连续时 512 B、不连续时两段各 256 B，失败时不消费错误块。　同读 [沿 vLLM 源码跟踪一次 prefill 交接](#p54)

- **图 55.01 · P1 修改**　什么时候可以消费目标块 · 源块 11、12 怎样填入目标块 31、32（独立 SVG · [L43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/02-decode-request-trace.md#L43) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/mooncake-pd-slots.svg) · 3 步 · 23.17 / 11.72 px）<br>
  源目标对齐和本地前缀画得清楚，但确认帧只展示成功。保留 11→31、12→32，增加一个目标失败时的分支，分列接收已结束与目标可读。

<a id="p56"></a>

### 56　一份 KV 缓存从生成到驱逐

**修订稿**　[一份 KV 缓存从生成到驱逐](../../content/mooncake/12-code-walkthrough/03-kvcache-lifecycle.md) · 1 张状态图

原审查 P1 · 正文 · 调试源码

**GPU 块归还后，Store 中的副本会一起消失吗？**

- **现状**　[L22–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/03-kvcache-lifecycle.md#L22-L54) 动画到 D 能使用为止，标题中的驱逐和 [L65–73](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/03-kvcache-lifecycle.md#L65-L73) 的异步查找、租约都在图外。
- **改法**　沿 48-token 手册追踪一个 key，区分本地 16、待加载 32、读租约到期、持有者退出及其他副本。
- **验收**　能说明哪些标识已失效、哪些对象仍可读，区分待查与明确未命中。　同读 [驱逐与高可用](#p19)

- **图 56.01 · P1 修改**　从计算完成到 Store 副本可读 · 同一份 KV 在设备、Store 和下一次请求之间（状态 SVG · [L22–54](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/03-kvcache-lifecycle.md#L22-L54) · 4 步 · 17.91 / 15.11 px）<br>
  原设备可释放、另一端查到与发布在同一帧，且没有驱逐状态。按不同所有者标块号、key 和可读副本，增加租约到期但仍驻留以及最后副本消失两帧。

<a id="p57"></a>

### 57　RDMA 数据传输详细流程

**修订稿**　[一批 RDMA 读取何时结束](../../content/mooncake/12-code-walkthrough/04-rdma-transfer-trace.md) · 1 张时序图、1 张状态图

原审查 P0 · 正文 · 调试源码

**批量读取里有一项失败，轮询循环还能结束吗？**

- **现状**　[L400–404](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/04-rdma-transfer-trace.md#L400-L404) 跳过失败的完成事件，[L499–504](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/04-rdma-transfer-trace.md#L499-L504) 却等返回数达到全批任务数。若每项只产生一次完成且无额外事件，失败一项就可能一直等待。[L551](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/04-rdma-transfer-trace.md#L551) 的 3 倍吞吐无测量依据。
- **改法**　修正示例，按工作请求 ID 记录成功和失败两种终态，单独处理轮询失败，删去未证实的性能数字。
- **验收**　专用队列两项一成一败时能结束，逐项返回结果，不会把整批标为成功。　同读 [RDMA Transport 实现](#p25)

- **图 57.01 · P1 重绘**　1. RDMA 传输流程概览 · 一次 RDMA Read 分成准备与读回两段（时序 SVG · [L12–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/04-rdma-transfer-trace.md#L12-L36) · 5 步 · 17.92 / 13.88 px）<br>
  图从远端 RNIC 访问缓冲直接跳到本地消费完成，缺数据回程，控制消息还指向缓冲区。分开描述交换与读取过程，画远端字节回到本地目标，再检查完成状态。

<a id="p58"></a>

### 58　跟踪一次 Conductor 前缀查询

**修订稿**　[跟踪一次 Conductor 前缀查询](../../content/mooncake/12-code-walkthrough/05-conductor-scheduling-trace.md) · 1 张时序图

原审查 P1 · 正文 · 调试源码

**如何区分 RPC 可用、事件已收、前缀真正命中？**

- **现状**　[L17–27](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/12-code-walkthrough/05-conductor-scheduling-trace.md#L17-L27) 演示空索引查询，注册发布者后怎样得到非空结果与驱逐后变化只有文字。
- **改法**　补同一组 32 个 token 的查询前后快照，画注册、BlockStored、查询、移除事件时序图，示意输出与实测分列。
- **验收**　能对照相同模型和块长，判断空结果是未注册、事件未到还是前缀不符。　同读 [Conductor 怎样为路由器查找 KV 前缀](#p15)

<a id="p59"></a>

## 59　术语索引

**修订稿**　[术语索引](../../content/mooncake/13-appendix/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**查缩写和查命令参数分别去哪里？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/13-appendix/_index.md#L9) 将所有术语汇到一个入口，难直达网络、存储或性能口径。
- **改法**　文字链接到分类锚点，保留固定版本接口文档作为参数入口，无需插图。
- **验收**　从目录可直接跳到 Segment 或有效请求容量所在组。　同读 [术语表与缩略词](#p60)

<a id="p60"></a>

### 60　术语表与缩略词

**修订稿**　[术语表与缩略词](../../content/mooncake/13-appendix/01-glossary.md) · 正文与表格

原审查 P1 · 附录 · 按需查阅

**TE、Segment、Replica 和对象名之间是什么关系？**

- **现状**　[L20–22](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/13-appendix/01-glossary.md#L20-L22)、179–182 两次定义 Store 和 TE，后一处把 TE 限定在 RDMA，和 TCP 实验冲突。[L108–109](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/mooncake/13-appendix/01-glossary.md#L108-L109) 将带宽样例写进定义。
- **改法**　合并同义条目，为存储与传输中的 segment 分别列使用者、标识和案例链接，用查阅表替代硬件常数。
- **验收**　同一术语只有一处主定义，读者能从 TE 找到无 RDMA 的 13 字节例子。　同读 [核心概念详解](#p06)
