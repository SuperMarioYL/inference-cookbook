# PyTorch 文章与配图审查

[返回修订总览](README.md) · 修订 59 页，含原 P0 4 页 · 现有 52 张 Mermaid、48 张 SVG，共 182 个 SVG 步骤。

把「一行张量操作如何执行」与「训练如何更新参数」分成两条线。首次接触推理时先看转置、派发与推理模式。训练、反向和分片留给需要追源码的读者。本文以站内 2.15.0 为阅读版本，梯度清零的最小反例另在 PyTorch 2.13.0 CPU 上复现。

**初读顺序**　[Tensor 基础教程](#p10) → [数据类型与设备](#p17) → [Dispatcher 核心实现](#p29) → [梯度模式与推理](#p38)

**深入阅读**　[TensorImpl 深度解析](#p15) → [DispatchKey 系统](#p28) → [Dispatch 代码路径调试](#p33) → [编译器栈概览](#p42) → [Guard 保护机制](#p47)

**本栏目录**　[栏目入口](#p01) · [扬帆起航](#p03) · [入门篇](#p09) · [基础知识](#p14) · [核心模块详解](#p22) · [代码走读](#p31) · [高级主题](#p41) · [附录](#p54)

**原 P0 对照**　[执行流程概览](#p07) · [Guard 保护机制](#p47) · [Triton 代码生成](#p49) · [分布式训练概览](#p50)

以下记录保留修订前的标题、问题与原图编号，供逐项核对。每页的“修订稿”链接打开当前正文，行号和图源回到审查时的提交。字号是旧图在桌面和手机正文栏的估算中位数，单位为 px。原图合并、改画或改成表格后不再沿用旧编号。参见[复核方法](README.md#checks)。

<a id="p01"></a>

## 01　PyTorch

**修订稿**　[PyTorch](../../content/pytorch/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**只有 CPU 可以跟到哪一步？**

- **现状**　[L8–16](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/_index.md#L8-L16) 用 mm 引出派发与编译，入口表拆成多条路线，未区分哪些例子可以原样运行。
- **改法**　在现有问题表加设备条件和可观察输出两列，串起 CPU 派发与图捕获，表格足够。
- **验收**　从首页两次点击内找到一个可运行的 CPU 小例子。　同读 [阅读指南](#p55)

<a id="p02"></a>

### 02　阅读路线入口

**修订稿**　[阅读路线入口](../../content/pytorch/READING_GUIDE.md) · 文字与示例

原审查 P2 · 导读 · 选读与导航

**从旧阅读路线链接进来该看哪一页？**

- **现状**　[L5](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/READING_GUIDE.md#L5) 只有通往附录的一条链接，用户多走一步。
- **改法**　将旧路径作为阅读指南的别名并保持可达，文字导航足够。
- **验收**　旧链接指向完整的四条路线。　同读 [阅读指南](#p55)

<a id="p03"></a>

## 03　扬帆起航

**修订稿**　[从安装到第一次算子调用](../../content/pytorch/00-overview/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**只读算子代码也必须编译框架吗？**

- **现状**　[L11](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/_index.md#L11) 只给最小 CPU 入口，后文提及 eager 和编译两支却没给对应链接。
- **改法**　用三行文字分别链接运行检查、算子追踪和编译概览，标题点明任务，无需配图。
- **验收**　能跳过构建直接验证 wheel。　同读 [开发环境搭建](#p05)

<a id="p04"></a>

### 04　PyTorch 源码架构全景

**修订稿**　[PyTorch 源码架构全景](../../content/pytorch/00-overview/01-architecture-overview.md) · 2 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 跟踪算子

**两个 CPU 张量相加时，谁选择了内核？**

- **现状**　[L12–49](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/01-architecture-overview.md#L12-L49) 把 torchgen 放在运行时核心层，[L152](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/01-architecture-overview.md#L152) 与 [L248](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/01-architecture-overview.md#L248) 又重复描述同一加法，读者难分构建和执行。
- **改法**　先跑加法，再分注册表的生成与查询，目录详情移到附录，对应到 Dispatcher 一章。
- **验收**　能从 [5,7,9] 反查 add.Tensor 的设备实现。　同读 [Dispatcher 核心实现](#p29)

- **图 04.01 · P1 重绘**　从 Python 调用到设备内核（Mermaid · flowchart · [L12–49](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/01-architecture-overview.md#L12-L49) · 16 / 15.18 px）<br>
  三层大框只连层名，构建工具混在运行路径中。把 torchgen 单列为构建期，用虚线指向绑定和注册表，实线跟一次 add。
- **图 04.02 · P1 修改**　三层之间的通信机制 · 两个 CPU 张量相加（时序 SVG · [L152–160](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/01-architecture-overview.md#L152-L160) · 4 步 · 17.92 / 13.88 px）<br>
  关键输入、签名和结果都藏在逐步图注里。将 [1,2,3]、[4,5,6]、add.Tensor、CPU 与 [5,7,9] 放回消息箭头。
- **图 04.03 · P2 合并**　模块依赖关系（Mermaid · flowchart · [L177–219](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/01-architecture-overview.md#L177-L219) · 9.81 / 4.46 px）<br>
  依赖图方向与开头相反，容易把底层依赖误读为调用。并入首图，仅保留本例用到的 ATen、c10 与绑定关系，标出依赖方向。
- **图 04.04 · P2 合并**　实战示例 - 追踪一个简单操作的完整链路（文本示意 · [L248–276](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/01-architecture-overview.md#L248-L276)）<br>
  字符长链重复加法时序，最后又跳到 CUDA。把 TensorIterator 与本机可查符号加到 CPU 示例图旁，CUDA 作为另一路文字提示。
- **图 04.05 · P2 修改**　torch.compile 编译器栈的架构位置（Mermaid · flowchart · [L325–354](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/01-architecture-overview.md#L325-L354) · 6.97 / 3.17 px）<br>
  FX 直达 Inductor，图上只能看到两类生成内核。以本例加法标出捕获边界，与编译概览一致补图处理和既有算子库分支。

<a id="p05"></a>

### 05　开发环境搭建

**修订稿**　[开发环境搭建](../../content/pytorch/00-overview/02-build-and-dev-env.md) · 1 张 Mermaid

原审查 P2 · 正文 · 跟踪算子

**导入的是安装包还是刚编译的本地版本？**

- **现状**　[L8–27](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/02-build-and-dev-env.md#L8-L27) 先装 wheel 又进入源码构建，检查真实加载路径排在后面，容易把两条路线串行执行。
- **改法**　开头按只跑示例、改原生内核分流，在两条路线末尾都指向同一检查段。
- **验收**　离开源码目录核对路径、版本和梯度 [2,4]。　同读 [Tensor 基础教程](#p10)

- **图 05.01 · P2 修改**　从固定 tag 构建（Mermaid · flowchart · [L42–48](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/02-build-and-dev-env.md#L42-L48) · 7.87 / 3.58 px）<br>
  构建过程清楚，但最后停在安装，没有验证加载的证据。末端连到解释器实际加载的库路径，标清改 Python 和改原生文件分别从哪一步重来。

<a id="p06"></a>

### 06　核心概念速览

**修订稿**　[核心概念速览](../../content/pytorch/00-overview/03-key-concepts.md) · 2 张 Mermaid

原审查 P1 · 正文 · 跟踪算子

**Dynamo 在哪一刻看到 Python 代码？**

- **现状**　[L272](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/03-key-concepts.md#L272) 写 Python 字节码，[L313](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/03-key-concepts.md#L313) 又写 Dynamo 拦截 Dispatcher，与 Dynamo 教程 [L123](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/03-key-concepts.md#L123) 不一致。
- **改法**　沿同一表达式先解释帧捕获，再交代图中算子的执行，让张量元数据、派发键与编译条件各有归属。
- **验收**　能指出帧钩子和内核选择的两个不同入口。　同读 [TorchDynamo 教程](#p45)

- **图 06.01 · P1 修改**　数据结构与运行时关系（Mermaid · flowchart · [L239–263](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/03-key-concepts.md#L239-L263) · 16 / 7.36 px）<br>
  DispatchKey 被画成主动注册内核的实体。将注册表画成算子和键对应到实现的结构，运行时从张量收集键后查表。
- **图 06.02 · P2 修改**　torch.compile 编译管线（Mermaid · flowchart · [L269–291](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/03-key-concepts.md#L269-L291) · 4.37 / 1.99 px）<br>
  guard 只有一条命中边，初次捕获和后续复用不易区分。将二次调用放在图左侧，命中绕开编译，未命中再查其他条目。
- **图 06.03 · P1 重绘**　概念分层速查表（Mermaid · flowchart · [L295–314](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/03-key-concepts.md#L295-L314) · 10.91 / 4.96 px）<br>
  运行时层到编译层的边标错了 Dynamo 的拦截位置。改从 Python 帧分出 eager 与编译两条路，分别标注 Dispatcher 和 FX 的职责。

<a id="p07"></a>

### 07　执行流程概览

**修订稿**　[执行流程概览](../../content/pytorch/00-overview/04-execution-flow-overview.md) · 2 张 Mermaid、1 张时序图、1 张状态图

原审查 P0 · 正文 · 跟踪算子

**何时清理梯度才不会丢掉本轮结果？**

- **现状**　[L299–304](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/04-execution-flow-overview.md#L299-L304) 反向后先清零再更新，照图操作会丢掉刚得到的梯度。[L386](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/04-execution-flow-overview.md#L386) 又把叶张量的 grad_fn 写成累加节点。
- **改法**　对齐优化器教程 L195–208，先清旧梯度再计算和更新。按计算图篇 L344 区分叶张量属性和累加节点。
- **验收**　w=2、损失 w²、学习率 0.1 的普通 SGD 更新到 1.6，叶张量 grad_fn 仍为空。　同读 [Optimizer 教程](#p13)

- **图 07.01 · P2 合并**　1.1 张量创建 - torch.randn() 的完整路径 · 创建一个 CPU 张量时传过哪些信息（时序 SVG · [L38–58](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/04-execution-flow-overview.md#L38-L58) · 4 步 · 17.92 / 13.88 px）<br>
  把返回值画成独立角色，且与创建路径一篇重复。保留调用者接收 2×3 张量的一步，分配与原地填充细节指向创建路径图。
- **图 07.02 · P1 修改**　1.2 前向传播 - model(x) 的调用链（Mermaid · sequenceDiagram · [L74–101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/04-execution-flow-overview.md#L74-L101) · 6.35 / 2.89 px）<br>
  前向图将求导包装和反向执行引擎共用一个名称。把可选 hook 放在前后，区分包装器、底层内核与为输出关联的反向节点。
- **图 07.03 · P1 重绘**　1.3 反向传播 - loss.backward() 的执行过程（Mermaid · sequenceDiagram · [L119–146](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/04-execution-flow-overview.md#L119-L146) · 6.08 / 2.77 px）<br>
  反向节点逐一排队且所有叶子最后才累加，缺少数据依赖。由一个 loss 分叉到输入和参数梯度，标出各自就绪时机和累加位置。
- **图 07.04 · P2 修改**　2.3 Inductor 后端 - 代码生成（Mermaid · flowchart · [L212–241](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/04-execution-flow-overview.md#L212-L241) · 4.83 / 2.2 px）<br>
  主线直接进入前反向分割，缺少是否需要反向的条件。标为训练示例，另引一条只执行前向的推理路线，注明选用的后端。
- **图 07.05 · P0 重绘**　3. 训练循环状态机（Mermaid · stateDiagram-v2 · [L260–312](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/04-execution-flow-overview.md#L260-L312) · 12.08 / 5.49 px）<br>
  参数更新先清空本步梯度，且互斥的 eager 和编译被画成并行分叉。用选择节点分流，把清零移至新一轮开头，沿边展示 grad 从空到 4 再用于更新。

<a id="p08"></a>

### 08　代码导航技巧

**修订稿**　[代码导航技巧](../../content/pytorch/00-overview/05-code-navigation-tips.md) · 1 张 Mermaid

原审查 P1 · 正文 · 跟踪算子

**从一行 torch.add 如何找到真正执行的代码？**

- **现状**　[L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/05-code-navigation-tips.md#L6) 许诺跟 mm，[L10](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/05-code-navigation-tips.md#L10) 起改跟 add，[L65–78](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/05-code-navigation-tips.md#L65-L78) 的 schema 又悬在调用链外。
- **改法**　全篇统一 add.Tensor，按查签名、看注册、对照运行日志组织，mm 留给派发调试。
- **验收**　能从一次 CPU 日志解释 AutogradCPU 和 CPU 为何先后出现。　同读 [Dispatch 代码路径调试](#p33)

- **图 08.01 · P1 修改**　1.4 生成的胶水代码（Mermaid · flowchart · [L63–91](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/05-code-navigation-tips.md#L63-L91) · 4.14 / 1.88 px）<br>
  YAML 声明与查表路径断开，求导包装直连 CPU。用虚线将声明连到生成物，用实线标出移除已处理键后再次分发的过程。
- **图 08.02 · P2 修改**　2.1 生成流水线（Mermaid · flowchart · [L101–130](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/05-code-navigation-tips.md#L101-L130) · 10.77 / 4.9 px）<br>
  按目录列出生成物，看不出哪个适合下断点。以 add 为例在输出旁列可搜索的绑定和注册符号，生成脚本路径按对应 tag 核对。
- **图 08.03 · P2 修改**　4.4 分发模式 - Dispatcher Key 栈（文本示意 · [L343–345](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/00-overview/05-code-navigation-tips.md#L343-L345)）<br>
  一条无条件的功能键链会让人以为每次加法都经过全部层。用前面实际的 AutogradCPU 再分发至 CPU 的两行日志替代，注明上下文。

<a id="p09"></a>

## 09　入门篇

**修订稿**　[入门篇](../../content/pytorch/01-introduction/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**张量、梯度、模块和优化器如何串成一步？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/_index.md#L9) 列了四个主题，读者还不知道按什么结果判断自己可以继续。
- **改法**　用四行文字列出视图共享、梯度、参数名、更新后的权重，逐项链接例子，无需配图。
- **验收**　能从权重未改变的问题直达优化器教程。　同读 [Tensor 基础教程](#p10)

<a id="p10"></a>

### 10　Tensor 基础教程

**修订稿**　[Tensor 基础教程](../../content/pytorch/01-introduction/01-tensor-basics-tutorial.md) · 1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 初学张量与训练

**转置后，为什么相同坐标会读到另一个数？**

- **现状**　[L217–221](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/01-tensor-basics-tutorial.md#L217-L221) 给出寻址公式，图选了在两种布局下都读到 5 的 [1,1]，看不出 stride 的作用。
- **改法**　先比较同一坐标，再追踪同一元素，接着用切片演示非零偏移并链接 Storage。
- **验收**　原张量 [0,1] 是 2，转置后 [0,1] 是 4，底层顺序不变。　同读 [TensorImpl 深度解析](#p15)

- **图 10.01 · P1 修改**　5. Tensor 内存布局图 · 从二维下标走到存储位置（独立 SVG · [L219](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/01-tensor-basics-tutorial.md#L219) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/torch-strides.svg) · 3 步 · 22.78 / 11.52 px）<br>
  交换轴前后高亮都落在偏移 4，无法分辨寻址差别。固定 [0,1]，画两根定位线指向偏移 1、3，再用 [1,0] 找回元素 2。
- **图 10.02 · P2 修改**　6.3 View 共享关系图 · 视图写入如何影响原张量（状态 SVG · [L283–299](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/01-tensor-basics-tutorial.md#L283-L299) · 3 步 · 17.91 / 15.11 px）<br>
  副本与原存储画在同一列，容易误读为仍指向相同地址。给副本另画从 0 起的两格，改写 v[0] 后同时标出原值 9 和副本值 1。

<a id="p11"></a>

### 11　Autograd 基础教程

**修订稿**　[Autograd 基础教程](../../content/pytorch/01-introduction/02-autograd-basics-tutorial.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 初学张量与训练

**反向时有梯度经过，为什么中间量的 .grad 还是空？**

- **现状**　[L76–97](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/02-autograd-basics-tutorial.md#L76-L97) 中间结果叫 y，[L110–123](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/02-autograd-basics-tutorial.md#L110-L123) 又叫 p，表中传播的数值还容易被读成持久保存的梯度。
- **改法**　统一 y，保留标量算例，先区分局部导数、传回的梯度和叶子累加，再解释 retain_grad。
- **验收**　运行后 x、w、b 梯度依次为 3、2、1，能说明 y 的默认行为。　同读 [计算图构建](#p19)

- **图 11.01 · P2 修改**　3. 计算图可视化（Mermaid · graph · [L80–101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/02-autograd-basics-tutorial.md#L80-L101) · 15.88 / 7.22 px）<br>
  正反向两张图上下分离，很难确定哪一步反传对应哪次前向。对齐 Mul 与 MulBackward、Add 与 AddBackward，反向从同一个 z 以 1 起步。
- **图 11.02 · P1 修改**　前向与反向传播对比 · 一次标量反向传播（状态 SVG · [L105–125](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/02-autograd-basics-tutorial.md#L105-L125) · 4 步 · 17.91 / 15.11 px）<br>
  表中 p 与代码 y 不一致，非叶梯度保存条件只在图注。统一为 y，把传播值与 .grad 分行，在本例末帧只给三个叶子填保存值。

<a id="p12"></a>

### 12　nn.Module 教程

**修订稿**　[nn.Module 教程](../../content/pytorch/01-introduction/03-nn-module-tutorial.md) · 1 张 Mermaid

原审查 P2 · 正文 · 初学张量与训练

**哪些成员会被优化器和状态字典发现？**

- **现状**　[L183–223](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/03-nn-module-tutorial.md#L183-L223) 用新模型展示注册树，紧接着 [L229](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/03-nn-module-tutorial.md#L229) 的遍历没有对应输出，难将节点对上键名。
- **改法**　沿用一个带 Linear 和 BatchNorm 的短模型，并排列 named_parameters、named_buffers 与 state_dict 输出。
- **验收**　能找到运行均值并说明它为何未列为可学习参数。　同读 [Module 核心机制](#p23)

- **图 12.01 · P2 重绘**　4. Module 树形结构（Mermaid · graph · [L185–221](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/03-nn-module-tutorial.md#L185-L221) · 5.47 / 2.49 px · 浅色、深色节点需查对比度）<br>
  第二组卷积与归一化没有展开，容易被理解成它们没有参数。缩成单组，边上标真实属性路径，叶子直接注明参数或缓冲，取消靠颜色查图例。

<a id="p13"></a>

### 13　Optimizer 教程

**修订稿**　[Optimizer 教程](../../content/pytorch/01-introduction/04-optimizer-tutorial.md) · 1 张状态图

原审查 P1 · 正文 · 初学张量与训练

**优化器更新之后，旧损失和梯度会不会跟着变？**

- **现状**　[L219–237](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/04-optimizer-tutorial.md#L219-L237) 将 w=1.6 和 L=4 并列，未标出损失来自更新前。[L252](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/04-optimizer-tutorial.md#L252) 又把所有累加都当作错误。
- **改法**　增加下一次前向，注明旧值的计算时刻，再对照有意跨微批累积的情况。
- **验收**　能预测下一次前向损失为 2.56，清零前旧梯度仍为 4。　同读 [Optimizer 基类设计](#p25)

- **图 13.01 · P1 修改**　6.1 训练循环状态图 · 一步 SGD 更新一个权重（状态 SVG · [L219–239](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/01-introduction/04-optimizer-tutorial.md#L219-L239) · 4 步 · 17.91 / 15.11 px）<br>
  同一帧混合新参数与旧损失，容易按等式误读。给损失标注计算轮次，增加第五帧重算 1.6²，并保留旧梯度直到清零。

<a id="p14"></a>

## 14　基础知识

**修订稿**　[基础知识](../../content/pytorch/02-fundamentals/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**查张量共享和查反向执行该从哪篇开始？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/_index.md#L9) 在同一段引入存储和求导，源码直达链接对初学者跨度较大。
- **改法**　按底层数据、反向依赖、符号形状分别给阅读入口和前置例子，三行表即可。
- **验收**　能从视图问题直接找到 TensorImpl，从梯度问题找到计算图。　同读 [核心概念速览](#p06)

<a id="p15"></a>

### 15　TensorImpl 深度解析

**修订稿**　[TensorImpl 深度解析](../../content/pytorch/02-fundamentals/01-tensorimpl-deep-dive.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 从张量追到实现

**原张量销毁后，视图为何还能读取数据？**

- **现状**　[L24](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/01-tensorimpl-deep-dive.md#L24) 将 TensorImpl 引用归零和 Storage 释放连写，[L93](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/01-tensorimpl-deep-dive.md#L93) 又说可共享，缺最后持有者的条件。
- **改法**　先并列原张量与转置视图，追踪各自元数据和共享存储，再介绍特殊字段，统一附录字段名。
- **验收**　删除原引用后视图仍可读，能解释谁持有底层存储。　同读 [Storage 和内存分配](#p16)

- **图 15.01 · P2 重绘**　2. TensorImpl 类结构总览（Mermaid · flowchart · [L32–78](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/01-tensorimpl-deep-dive.md#L32-L78) · 4.78 / 2.17 px）<br>
  核心变量罗列过密，难找到转置操作实际改变的字段。并列两份 TensorImpl，用同一条存储引用和两组 sizes、strides 表示共享。
- **图 15.02 · P2 删除**　6. ExtraMeta - 扩展元数据（Mermaid · flowchart · [L293–325](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/01-tensorimpl-deep-dive.md#L293-L325) · 6.76 / 3.07 px · 深色节点需查对比度）<br>
  大段用途说明塞进节点，图本身只有从属关系。按可选元数据、何时出现、访问入口排三列表，链接符号形状例子。
- **图 15.03 · P1 修改**　8. TensorImpl 到原始数据的内存布局（Mermaid · flowchart · [L388–432](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/01-tensorimpl-deep-dive.md#L388-L432) · 4.8 / 2.18 px）<br>
  从张量到裸指针只画一条链，看不到 view 的偏移。加第二个 TensorImpl 指向同一 StorageImpl，给两条访问线标元素偏移和字节地址。
- **图 15.04 · P1 合并**　8. TensorImpl 到原始数据的内存布局（文本示意 · [L436–442](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/01-tensorimpl-deep-dive.md#L436-L442)）<br>
  本段只追到基址，下一段 L448 才出现 storage_offset，两个地址容易混淆。合入上一图，用 float32 切掉首元素展示首地址增加 4 字节。

<a id="p16"></a>

### 16　Storage 和内存分配

**修订稿**　[Storage 和内存分配](../../content/pytorch/02-fundamentals/02-storage-and-allocator.md) · 1 张 Mermaid、1 张时序图、1 张状态图

原审查 P1 · 正文 · 从张量追到实现

**切片、克隆和写时复制分别何时分配新数据？**

- **现状**　[L426](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/02-storage-and-allocator.md#L426) 的分配例子为 3×4，[L497](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/02-storage-and-allocator.md#L497) 转到内部 CoW，[L604](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/02-storage-and-allocator.md#L604) 又换百万元素，成本失去共同基准。
- **改法**　固定一组 CPU float32 输入，对照普通切片、clone 和内部 CoW 的分配时点，再链接 CUDA 缓存池。
- **验收**　能给出 3×4 占 48 字节，并指出哪一步只增加元数据。　同读 [CUDA 内存管理教程](#p52)

- **图 16.01 · P2 重绘**　2. Storage 与 StorageImpl 层级关系（Mermaid · flowchart · [L30–89](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/02-storage-and-allocator.md#L30-L89) · 6.97 / 3.17 px）<br>
  类成员、分配器分支和实际内存挤在一起。突出 Storage 到 StorageImpl 的共享引用和 DataPtr 的释放责任，设备分支另列注释。
- **图 16.02 · P2 修改**　7. 内存分配时序（Mermaid · sequenceDiagram · [L426–452](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/02-storage-and-allocator.md#L426-L452) · 6.01 / 2.73 px）<br>
  申请 48 字节后就返回 randn，容易把分配当成初始化。保留 3×4 和步幅 [4,1]，在返回前加一次原地随机填充，注明示意调用层次。
- **图 16.03 · P2 保留**　8.3 CoW 状态转换 · 写时复制怎样拆开共享数据（状态 SVG · [L497–513](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/02-storage-and-allocator.md#L497-L513) · 3 步 · 17.91 / 15.11 px）<br>
  A、B 从共享块甲到 B 独占块乙，已能解释分离时机。保留 5 和 8 的数值，把仅适用于内部 CoW 的限定放在图题旁。
- **图 16.04 · P2 重绘**　10. 完整的内存管理示例（文本示意 · [L604–622](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/02-storage-and-allocator.md#L604-L622)）<br>
  字符链含平台特定分配细节，无法横向比较三个操作。改表列存储编号、元素偏移和新增数据字节，区分克隆整个 t 与克隆切片。

<a id="p17"></a>

### 17　数据类型与设备

**修订稿**　[数据类型与设备](../../content/pytorch/02-fundamentals/03-dtype-device-layout.md) · 1 张状态图

原审查 P1 · 正文 · 从张量追到实现

**channels_last 会不会改变张量的逻辑维度顺序？**

- **现状**　[L363–390](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/03-dtype-device-layout.md#L363-L390) 用 NHWC 标内存格式，未在图中保留相同逻辑 shape，易与 permute 混用。
- **改法**　先给四维张量，比较 shape、stride 和连续性，再查枚举，链接视图与卷积。
- **验收**　切换内存格式后 shape 不变，能以 stride 定位同一元素。　同读 [Tensor 基础教程](#p10)

- **图 17.01 · P2 删除**　1.2 类型分类全景（Mermaid · graph · [L49–109](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/03-dtype-device-layout.md#L49-L109) · 1.83 / 0.83 px）<br>
  五十多行类型树只承担枚举检索。改按常用 dtype、单元素字节数和适用条件制表，罕见项链接固定版本枚举。
- **图 17.02 · P1 重绘**　5. 四大属性的关系图（Mermaid · graph · [L363–398](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/03-dtype-device-layout.md#L363-L398) · 6.89 / 3.13 px）<br>
  Device、Layout 和 MemoryFormat 分支掩盖逻辑形状与物理次序之别。同一 NCHW 尺寸并排画两个存储条，标出通道轴的步幅变化。

<a id="p18"></a>

### 18　Tensor 创建代码路径

**修订稿**　[Tensor 创建代码路径](../../content/pytorch/02-fundamentals/04-tensor-creation-codepath.md) · 1 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 从张量追到实现

**randn 先得到哪块内存，什么时候写入随机数？**

- **现状**　[L14–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/04-tensor-creation-codepath.md#L14-L39) 用 2×3、24 字节，[L48](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/04-tensor-creation-codepath.md#L48) 改为 3×4，[L135](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/04-tensor-creation-codepath.md#L135) 又把分配和填充画成两条平行边。
- **改法**　沿用 2×3，依次查看绑定、设备选择、empty 与 normal_，把 CPU 实例和其他设备说明分开。
- **验收**　能标出 24 字节逻辑容量、[3,1] 步幅与填充顺序。　同读 [PyTorch 源码架构全景](#p04)

- **图 18.01 · P2 修改**　0. 调用全景 · randn(2, 3) 创建哪些数据（时序 SVG · [L16–40](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/04-tensor-creation-codepath.md#L16-L40) · 5 步 · 17.92 / 13.88 px）<br>
  分配和填充次序正确，容量与步幅只出现在图注。在申请和返回边直接显示 24 B、[3,1]，标出同一数据区被原地写入。
- **图 18.02 · P1 重绘**　2.2 DispatchKey 选择决策（Mermaid · graph · [L111–137](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/04-tensor-creation-codepath.md#L111-L137) · 10.36 / 4.71 px）<br>
  末端两个平行分支隐藏了 normal_ 对 empty 结果的依赖。按 CPU 示例顺序连接空张量、原地填充、返回，设备键按本版本分发表复核。

<a id="p19"></a>

### 19　计算图构建

**修订稿**　[计算图构建](../../content/pytorch/02-fundamentals/05-computational-graph.md) · 2 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 从张量追到实现

**沿 loss.grad_fn 能看到矩阵乘还是逐元素乘？**

- **现状**　[L24–38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/05-computational-graph.md#L24-L38) 用 x @ w 和 MmBackward，[L310–319](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/05-computational-graph.md#L310-L319) 换成 x*w 和 MulBackward，读者无法对照两图。
- **改法**　全篇用一个二维矩阵乘加偏置求和的例子，把实际 next_functions 与概念图逐项对应。
- **验收**　能从加法两条边追到偏置和矩阵乘，再分别找到 x 与 w。　同读 [Autograd 基础教程](#p11)

- **图 19.01 · P2 修改**　2. DAG 结构总览（Mermaid · graph · [L22–48](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/05-computational-graph.md#L22-L48) · 5.66 / 2.57 px · 深色节点需查对比度）<br>
  图把引擎启动的根和 loss 上可见的 grad_fn 接在一起。分隔引擎入口与可遍历的节点，从 SumBackward 标出读者实际开始的位置。
- **图 19.02 · P2 修改**　4.2 Node 与 Edge 的类关系（Mermaid · classDiagram · [L233–275](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/05-computational-graph.md#L233-L275) · 8.33 / 3.79 px）<br>
  Node 的方法清单冲淡 Edge 中目标节点与输入槽的含义。只留 next_edges、function、input_nr，旁列一条从加法到矩阵乘的边实例。
- **图 19.03 · P1 修改**　5. grad_fn 链 - 从输出追溯到输入 · 从 loss 的反向边追到三个叶子（状态 SVG · [L306–322](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/05-computational-graph.md#L306-L322) · 3 步 · 17.91 / 15.11 px）<br>
  状态表换成 MulBackward，与开头矩阵乘不一致。用 MmBackward 对齐首图，逐步高亮加法的偏置支路和矩阵乘的两个输入。

<a id="p20"></a>

### 20　引擎执行机制

**修订稿**　[引擎执行机制](../../content/pytorch/02-fundamentals/06-engine-execution.md) · 1 张 Mermaid、1 张时序图、1 张状态图

原审查 P1 · 正文 · 从张量追到实现

**两个分支都用到 u，执行器何时可以调度 u 的反向节点？**

- **现状**　[L507–529](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/06-engine-execution.md#L507-L529) 把缺几份贡献、累计梯度与最终 dx 放进同一格，数字单位不断变化。
- **改法**　把 u=2x、y=u²+3u 前移，先做数值推演再对应 InputBuffer、依赖计数与就绪队列，重入另讲。
- **验收**　调换两个分支到达顺序，均只入队一次并得到 dx=14。　同读 [Backward 代码路径调试](#p32)

- **图 20.01 · P2 修改**　8.1 总体流程图（Mermaid · flowchart · [L312–351](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/06-engine-execution.md#L312-L351) · 13.46 / 6.12 px）<br>
  从 Python 到任务完成的长图让一次排队跨过多个小节。分为创建 GraphTask 与工作线程消费两段，用同一个任务编号衔接。
- **图 20.02 · P1 重绘**　8.5 反向传播序列图 · 两个分支何时可以共同反传（状态 SVG · [L511–531](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/06-engine-execution.md#L511-L531) · 4 步 · 17.91 / 15.11 px）<br>
  共享输入一行先列项数再列梯度，无法一眼判断何时入队。分行显示剩余依赖 2→1→0、du 0→4→7、就绪状态以及 dx=14。
- **图 20.03 · P2 修改**　9.4 线程调度状态图（Mermaid · stateDiagram-v2 · [L582–611](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/06-engine-execution.md#L582-L611) · 10.63 / 4.83 px）<br>
  工作线程状态、嵌套反向与任务完成混用一套状态。分开线程和 GraphTask 两条泳道，只在嵌套、唤醒和完成处连边。

<a id="p21"></a>

### 21　符号化形状推导

**修订稿**　[符号化形状推导](../../content/pytorch/02-fundamentals/07-symbolic-shapes.md) · 1 张 Mermaid

原审查 P1 · 正文 · 从张量追到实现

**把 (3,4) 换成 (5,4)，哪些形状条件仍然成立？**

- **现状**　[L325–343](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/07-symbolic-shapes.md#L325-L343) 将静态和动态条件汇入同一检查，失败就写成重编译，未体现其他缓存候选。
- **改法**　先展示两组约束对同一新输入的判断，再解释 SymInt 的表示，缓存处理转到 guard 篇。
- **验收**　在给定条件下能判断 s0=5 满足下界 2，但不满足等于 3。　同读 [Guard 保护机制](#p47)

- **图 21.01 · P2 修改**　2.2 决策树 - SymInt 的取值路径（Mermaid · graph · [L78–114](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/07-symbolic-shapes.md#L78-L114) · 6.93 / 3.15 px）<br>
  将内联与堆存储直接命名为 eager 和 compile，掩盖常量也可能走堆路径。按值的表示分类，保留 42、极小负数和符号表达式三个例子。
- **图 21.02 · P1 重绘**　5.2 符号化形状的生命周期（Mermaid · graph · [L322–349](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/07-symbolic-shapes.md#L322-L349) · 15.77 / 7.17 px）<br>
  两组条件在编译阶段汇合，运行时失去区别。双列分别代入 5，展示静态条件失配、动态条件命中，失配先继续查找缓存。

<a id="p22"></a>

## 22　核心模块详解

**修订稿**　[核心模块详解](../../content/pytorch/03-core-modules/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**模块注册和算子注册有什么区别？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/_index.md#L9) 把参数管理、优化器、派发放在一段里，初学者容易混淆两种注册。
- **改法**　以 self.proj 和 aten::mm 做两行对照表，分别链接持有者、注册入口和查询方法，无需流程图。
- **验收**　能为找不到权重和缺少设备实现选不同入口。　同读 [nn.Module 教程](#p12)

<a id="p23"></a>

### 23　Module 核心机制

**修订稿**　[Module 核心机制](../../content/pytorch/03-core-modules/01-module-core-mechanism.md) · 3 张 Mermaid

原审查 P1 · 正文 · 理解模块与派发

**给模块属性重新赋值会怎样改变注册表？**

- **现状**　[L142–145](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/01-module-core-mechanism.md#L142-L145) 与 [L164–166](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/01-module-core-mechanism.md#L164-L166) 代码明确抛出 TypeError，[L183–218](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/01-module-core-mechanism.md#L183-L218) 的图只画成功分支，普通值覆盖已注册参数时无出口。
- **改法**　先用参数、子模块和普通属性观察注册，再检验同名替换与置空，最后接模块遍历。
- **验收**　能列出赋值前后参数名，并辨别被拒绝的赋值。　同读 [Functional vs Module](#p35)

- **图 23.01 · P2 修改**　2.2 初始化的核心数据结构（Mermaid · classDiagram · [L69–111](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/01-module-core-mechanism.md#L69-L111) · 15.64 / 7.11 px）<br>
  类图列出大量 hook 字典，注册数据的归属不突出。首层只画 _parameters、_buffers、_modules 与普通属性，各放一个可打印的名字。
- **图 23.02 · P1 重绘**　3.2 决策流程图（Mermaid · flowchart · [L183–218](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/01-module-core-mechanism.md#L183-L218) · 5.86 / 2.66 px · 浅色、深色节点需查对比度）<br>
  所有出口都叫完成注册，连普通属性也汇入该节点。对已注册名称明确区分允许置空、替换和类型错误，单独标出普通属性。
- **图 23.03 · P2 修改**　6.3 模块树遍历示例（Mermaid · graph · [L372–402](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/01-module-core-mechanism.md#L372-L402) · 7.24 / 3.29 px · 浅色、深色节点需查对比度）<br>
  树的边表示父子关系，序号表示遍历，两套读法混在节点名中。保留 features 和 classifier 两支，右侧并列 named_modules 的真实打印顺序。

<a id="p24"></a>

### 24　Module Hooks 系统

**修订稿**　[Module Hooks 系统](../../content/pytorch/03-core-modules/02-module-hooks-system.md) · 1 张 Mermaid、1 张时序图

原审查 P2 · 正文 · 理解模块与派发

**为什么 module(2) 得到 16，直接调用 forward 却不同？**

- **现状**　[L184–206](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/02-module-hooks-system.md#L184-L206) 名为完整流程，实际只有两个局部 hook，下一节又进入实现摘录，缺可运行对照。
- **改法**　把前置加一、主体乘二、后置加十写成可执行短例，先比较入口，再加全局钩子和移除句柄。
- **验收**　使用模块入口得到 16，移除两个 hook 后回到 4。　同读 [Module 核心机制](#p23)

- **图 24.01 · P2 修改**　5.2 完整执行流程 · 一次模块调用中谁能替换数值（时序 SVG · [L186–206](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/02-module-hooks-system.md#L186-L206) · 4 步 · 17.92 / 13.88 px）<br>
  替换过程有完整数值，但箭头只写动作，读者需逐帧记忆。把 2→3→6→16 直接写到对应消息上，注明局部 hook 限定。
- **图 24.02 · P2 修改**　6.1 全局 Hook 的完整调用流程（Mermaid · flowchart · [L299–331](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/02-module-hooks-system.md#L299-L331) · 13.7 / 6.23 px · 浅色、深色节点需查对比度）<br>
  求导准备与编译分支盖过本节的全局和局部先后关系。抽出普通调用，沿 forward 两侧各列全局再局部，旁列实测回调日志。

<a id="p25"></a>

### 25　Optimizer 基类设计

**修订稿**　[Optimizer 基类设计](../../content/pytorch/03-core-modules/03-optimizer-base-class.md) · 2 张 Mermaid

原审查 P1 · 正文 · 理解模块与派发

**优化器的动量如何在恢复后找到对应参数？**

- **现状**　[L315–342](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/03-optimizer-base-class.md#L315-L342) 把整数 ID 解释为张量不可序列化，但状态本身就保存动量张量。
- **改法**　用两组参数串起运行时对象、保存的 ID 与装载时映射，说明顺序要求，链接模块序列化。
- **验收**　可跟踪同一个动量到恢复后的参数，并核对下一步更新。　同读 [Optimizer 教程](#p13)

- **图 25.01 · P2 重绘**　1.1 类结构总览（Mermaid · classDiagram · [L14–56](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/03-optimizer-base-class.md#L14-L56) · 15.64 / 7.11 px）<br>
  继承关系无法回答 state 和 param_groups 怎样关联。画两组不同学习率的参数，由每个实际参数连过去找到自己的动量。
- **图 25.02 · P2 修改**　5.2 step() 执行流程（Mermaid · flowchart · [L242–266](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/03-optimizer-base-class.md#L242-L266) · 16 / 7.6 px）<br>
  分析器和装饰器层层展开，子类更新只剩一格。保留前置处理、读取梯度、写状态和后置处理，显式注明哪些是基类和子类职责。
- **图 25.03 · P2 合并**　7. Hook 系统（文本示意 · [L377–379](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/03-optimizer-base-class.md#L377-L379)）<br>
  五段字符箭头重复了 step 流程的 hook 顺序。在前图标明全局先于实例的前置顺序及反向的后置顺序，删除重复链。

<a id="p26"></a>

### 26　Adam 算法分析

**修订稿**　[Adam 算法分析](../../content/pytorch/03-core-modules/04-adam-algorithm-analysis.md) · 1 张状态图

原审查 P1 · 正文 · 理解模块与派发

**相同梯度下 Adam 和 AdamW 第一步更新结果有什么差别？**

- **现状**　[L76–92](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/04-adam-algorithm-analysis.md#L76-L92) 在单独衰减后中止，[L390–423](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/04-adam-algorithm-analysis.md#L390-L423) 还把融合路径概括成一次启动且性能最优。
- **改法**　把初始矩、校正和最终参数算完。分开解释实现选择与测量，注明设备、类型分组和测试条件。
- **验收**　初始矩为零并忽略极小 ε 时，两条路径约得 1.990 和 1.988。　同读 [Optimizer 基类设计](#p25)

- **图 26.01 · P1 修改**　2.2 AdamW 的解耦权重衰减 · 同一权重，两种衰减位置（状态 SVG · [L76–92](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/04-adam-algorithm-analysis.md#L76-L92) · 3 步 · 17.91 / 15.11 px）<br>
  现有 2 与 1.998 只代表衰减后的中间值。补一帧显示送入矩估计的 1.2 与 1 如何形成校正项，再并列更新后权重。
- **图 26.02 · P1 修改**　5.1 算法流程图（Mermaid · flowchart · [L264–303](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/04-adam-algorithm-analysis.md#L264-L303) · 9.23 / 4.2 px）<br>
  显式 False 和未指定选项共用自动检测出口，三条执行细节又混在选择图里。按固定版本核对默认选择条件，给三个实现各一个终点。
- **图 26.03 · P1 重绘**　5.4 三种实现的性能对比（Mermaid · flowchart · [L390–417](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/04-adam-algorithm-analysis.md#L390-L417) · 6.56 / 2.98 px）<br>
  示意的启动次数被画成所有输入都成立的性能结论。同一组参数按操作和分组排矩阵，圈出融合范围，实际启动次数留给 profiler 核对。

<a id="p27"></a>

### 27　学习率调度器

**修订稿**　[学习率调度器](../../content/pytorch/03-core-modules/05-lr-scheduler.md) · 正文与表格

原审查 P1 · 正文 · 理解模块与派发

**调度器改的学习率从哪一次参数更新开始生效？**

- **现状**　[L366–381](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/05-lr-scheduler.md#L366-L381) 给类型选择树，[L399](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/05-lr-scheduler.md#L399) 转恢复顺序，中间没有展示恢复点前后的实际学习率。
- **改法**　用一个小型 StepLR 例子先列更新时与调度后的值，再讲其他策略和中途恢复，明确每个计数的单位。
- **验收**　中断恢复与连续训练下一步使用相同学习率。　同读 [Adam 算法分析](#p26)

- **图 27.01 · P2 重绘**　4. 调度器类型决策流程（Mermaid · flowchart · [L366–381](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/05-lr-scheduler.md#L366-L381) · 4.88 / 2.22 px）<br>
  只按名称选择退火方式，看不出按 batch 或 epoch 调用的后果。画共轴阶梯曲线与调用刻度，在一次下降处标更新前、调度后及保存点。

<a id="p28"></a>

### 28　DispatchKey 系统

**修订稿**　[DispatchKey 系统](../../content/pytorch/03-core-modules/06-dispatch-key-system.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 理解模块与派发

**张量带着多个键，为何一次调用只执行其中一些实现？**

- **现状**　[L274–297](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/06-dispatch-key-system.md#L274-L297) 将约 16 位画成固定分界，[L424–437](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/06-dispatch-key-system.md#L424-L437) 把候选顺序写成执行链，缺少按算子过滤。
- **改法**　先跟一条具体调用，依次列输入键、线程设置、可执行键、所选内核，再回看编码，链接 fallthrough 一篇。
- **验收**　能用一次分发日志区分候选键和真正进入的包装器。　同读 [Dispatcher 核心实现](#p29)

- **图 28.01 · P2 修改**　1. 概述（Mermaid · flowchart · [L18–44](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/06-dispatch-key-system.md#L18-L44) · 7.36 / 3.35 px）<br>
  已经画出 key_mask，未说明它为何随算子变化。把算子名和对应的过滤掩码一起送入选择步骤，标出最高优先级键从哪里来。
- **图 28.02 · P2 删除**　4.1 整体分类（Mermaid · flowchart · [L144–191](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/06-dispatch-key-system.md#L144-L191) · 5.32 / 2.42 px）<br>
  大类下堆满枚举名，读者无法据此拼出一个具体键。用分类表并列功能、后端、别名和组合例子，把全集留给版本源码。
- **图 28.03 · P1 重绘**　5.2 位布局（Mermaid · flowchart · [L270–292](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/06-dispatch-key-system.md#L270-L292) · 9.68 / 4.4 px）<br>
  两个子图罗列 16 与 48，像固定的二进制协议。按低位到高位画连续位带，分界写 num_backends，示例位号按目标 tag 核实。
- **图 28.04 · P1 修改**　6.2 调度顺序（Mermaid · flowchart · [L398–418](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/06-dispatch-key-system.md#L398-L418) · 16 / 14.5 px · 深色节点需查对比度）<br>
  无条件的长箭头会被读成每次必经的调用栈。改为带优先方向的候选列表，用一次 CPU 操作高亮实际参与的键。
- **图 28.05 · P1 合并**　6.3 优先级示意（文本示意 · [L424–437](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/06-dispatch-key-system.md#L424-L437)）<br>
  字符链未区分候选顺序和实际执行，重复列出 CUDABit。与优先级图共用一个输入，分别标出去重、过滤和最终设备实现。
- **图 28.06 · P2 修改**　7.5 TLS 状态转换（Mermaid · stateDiagram-v2 · [L517–546](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/06-dispatch-key-system.md#L517-L546) · 9.35 / 4.25 px）<br>
  线程状态与键变化交错，guard 析构直接指向终止。并列进入、作用域内和退出后的 included 与 excluded，展示退出后恢复原集合。

<a id="p29"></a>

### 29　Dispatcher 核心实现

**修订稿**　[Dispatcher 核心实现](../../content/pytorch/03-core-modules/07-dispatcher-core.md) · 3 张 Mermaid、2 张时序图

原审查 P1 · 正文 · 理解模块与派发

**mm 经由 AutogradCPU 后，为什么不会再次进入自身？**

- **现状**　[L565–589](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/07-dispatcher-core.md#L565-L589) 前向内核获得控制后，下一条边直接从求导包装返回调用者，缺少结果回传。
- **改法**　先走一次含梯度的 CPU mm，标调用栈、键集合变化和返回路径，再回查类结构与注册表。
- **验收**　可指出第一次和重新分发选中的键，以及 grad_fn 关联时刻。　同读 [Dispatch 代码路径调试](#p33)

- **图 29.01 · P2 合并**　2. 前置知识（文本示意 · [L42–48](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/07-dispatcher-core.md#L42-L48)）<br>
  位布局与 DispatchKey 篇重复且没有本例数据。仅保留 mm 用到的功能和后端对照，链接上一章的同一位图。
- **图 29.02 · P2 修改**　3.3 整体类图（Mermaid · classDiagram · [L121–163](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/07-dispatcher-core.md#L121-L163) · 11.44 / 5.2 px）<br>
  类字段列表淹没了句柄怎样找到算子记录。从 mm 的句柄画到 OperatorEntry 和函数表，旁注对象持有与临时访问的不同。
- **图 29.03 · P2 保留**　5.3 dispatchTable\_ vs kernels\_ 的分离设计（Mermaid · graph · [L267–282](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/07-dispatcher-core.md#L267-L282) · 9.66 / 4.39 px）<br>
  已经分开注册更新与运行时查询，适合解释两份数据的必要性。保留方向及冷、热路径字样，配一条 mm 的键到内核映射作图注。
- **图 29.04 · P2 修改**　6.2 调用序列图（Mermaid · sequenceDiagram · [L331–352](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/07-dispatcher-core.md#L331-L352) · 5.46 / 2.48 px）<br>
  时序只标方法名，无法跟实际参数对照。在提取、查表和执行三条消息上分别写输入设备、命中键和返回形状。
- **图 29.05 · P1 修改**　7.4 提取流程图（Mermaid · flowchart · [L442–460](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/07-dispatcher-core.md#L442-L460) · 16 / 12.44 px · 深色节点需查对比度）<br>
  L419–422 对 TensorList 逐项合并，图却让非单个 Tensor 的参数全走跳过分支。补张量列表展开，或把图题明确限定为 mm 的两个张量。
- **图 29.06 · P1 修改**　9.3 Autograd 中的 Redispatch 实例 · 一次 CPU mm 的重新分发（时序 SVG · [L565–589](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/07-dispatcher-core.md#L565-L589) · 5 步 · 17.92 / 13.88 px）<br>
  CPU 执行结束后没有边把结果交还求导层。加虚线从内核经 Dispatcher 返回包装器，再将关联反向节点的结果还给调用方。
- **图 29.07 · P2 合并**　9.4 Redispatch 链路的一般模式（Mermaid · flowchart · [L617–626](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/07-dispatcher-core.md#L617-L626) · 7.38 / 3.35 px · 深色节点需查对比度）<br>
  一般模式图和前面的具体时序图重复，还把可选包装画成固定层级。在 mm 图侧注每次重新分发排除已处理层的规则。

<a id="p30"></a>

### 30　算子注册机制

**修订稿**　[算子注册机制](../../content/pytorch/03-core-modules/08-operator-registration.md) · 1 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 理解模块与派发

**写一个 CPU 自定义算子时需要哪些注册？**

- **现状**　[L146–175](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/08-operator-registration.md#L146-L175) 说明 fallback 为后端全局信息，图却把它画成每个算子就绪前的必经第三步。
- **改法**　先做最小 schema 与 CPU 实现，再单讲后端缺省处理，按注册时间和调用时间分别解释。
- **验收**　能从注册表找到自定义 CPU 内核，并说明缺少其他设备实现时查什么。　同读 [Dispatcher 核心实现](#p29)

- **图 30.01 · P1 重绘**　3.4 三层注册流程图（Mermaid · flowchart · [L153–175](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/08-operator-registration.md#L153-L175) · 8.6 / 3.91 px）<br>
  三种职责被顺序箭头写成三个必需阶段。让定义与实现分别指向同一算子记录，后端 fallback 作为单独来源连接表更新。
- **图 30.02 · P2 修改**　4.3 TorchLibraryInit 初始化序列（Mermaid · sequenceDiagram · [L269–296](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/08-operator-registration.md#L269-L296) · 9.25 / 4.21 px）<br>
  静态初始化涉及多次注册，图中没有具体算子让人对齐声明与实现。给 m.def 和 m.impl 填同一限定名，在实现边补 CPU 键。
- **图 30.03 · P2 合并**　6.3 代码生成流程（Mermaid · flowchart · [L480–520](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/08-operator-registration.md#L480-L520) · 5.25 / 2.39 px）<br>
  又从 YAML 讲到全部生成文件，与代码导航的生成图交叉。引用导航图，只补生成注册代码如何进入本篇手工注册所用的入口。
- **图 30.04 · P2 修改**　7.1 Schema 格式（文本示意 · [L542–546](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/03-core-modules/08-operator-registration.md#L542-L546)）<br>
  插入符与中英文字宽混用，星号和返回值的指向依赖字体。用字段、原文、含义三列列出 aten、add、Tensor、星号和返回类型，保留一行完整 schema 便于检索。

<a id="p31"></a>

## 31　代码走读

**修订稿**　[代码走读](../../content/pytorch/04-code-walkthrough/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**第一次走读代码该先打哪个断点？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/_index.md#L9) 同时提到反向、派发、检查点与自定义求导，缺少现象到入口的映射。
- **改法**　用问题、最小调用和对应篇目的链接表区分四类任务，无需另图。
- **验收**　读者能区分反向图没有建立与已经建立却未执行的问题。　同读 [代码导航技巧](#p08)

<a id="p32"></a>

### 32　Backward 代码路径调试

**修订稿**　[Backward 代码路径调试](../../content/pytorch/04-code-walkthrough/01-backward-codepath-debug.md) · 2 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 调试源码

**共享节点为什么不能在第一份梯度到达时就执行？**

- **现状**　[L14–50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/01-backward-codepath-debug.md#L14-L50) 先铺全局时序，[L227](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/01-backward-codepath-debug.md#L227) 的双分支只叫 A 和 B，很难对照引擎篇的数值。
- **改法**　复用 u=2x 的平方和线性分支，按断点列 dependencies、缓冲值、入队与实际执行的变化。
- **验收**　能在 4 与 3 合成 7 的时刻指出何时允许入队。　同读 [引擎执行机制](#p20)

- **图 32.01 · P2 修改**　1. 全局调用链概览（Mermaid · sequenceDiagram · [L14–50](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/01-backward-codepath-debug.md#L14-L50) · 3.99 / 1.82 px）<br>
  入口与工作线程的往返混在过长的单图。将 Python、C++ 启动和工作线程分段，给 execute、入队和累加处加可搜索符号。
- **图 32.02 · P1 修改**　5. 依赖计算 - compute_dependencies() · 共享节点怎样等齐两个梯度（时序 SVG · [L227–247](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/01-backward-codepath-debug.md#L227-L247) · 4 步 · 17.92 / 13.88 px）<br>
  只有消息动作，依赖计数在图注中。给两条入边写平方项 4 与线性项 3，节点旁固定展示剩余依赖 2→1→0。
- **图 32.03 · P2 修改**　8. evaluate_function() - 节点执行与梯度分发（Mermaid · flowchart · [L451–481](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/01-backward-codepath-debug.md#L451-L481) · 10.39 / 4.73 px · 深色节点需查对比度）<br>
  执行、流同步和缓冲处理同时展开，难定位本例会走哪条边。以普通 CPU 路径为主，标出追加贡献、检查就绪及推入队列，设备同步另注。

<a id="p33"></a>

### 33　Dispatch 代码路径调试

**修订稿**　[Dispatch 代码路径调试](../../content/pytorch/04-code-walkthrough/02-dispatch-codepath-debug.md) · 2 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 调试源码

**只用 CPU 怎么验证 mm 确实发生过重新分发？**

- **现状**　[L71–83](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/02-dispatch-codepath-debug.md#L71-L83) 有 CPU 示例和简化日志，[L108](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/02-dispatch-codepath-debug.md#L108) 说明输出依赖构建条件，[L219–242](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/02-dispatch-codepath-debug.md#L219-L242) 主时序又切到 CUDA，缺少逐项对应。
- **改法**　把 CPU 的两行日志与时序贴在一起，标注构建前提。CUDA 在相同边界对照设备实现。
- **验收**　能按日志解释求导包装与设备实现的先后，区分注册表和调用记录。　同读 [DispatchKey 系统](#p28)

- **图 33.01 · P1 修改**　5.2 完整分发链路（Mermaid · sequenceDiagram · [L219–242](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/02-dispatch-codepath-debug.md#L219-L242) · 5.33 / 2.42 px）<br>
  六条泳道同时引入 CUDA 专有实现，CPU 用户不易对应。维持求导层往返，调用边写设备无关角色，末端并列 CPU 与 CUDA 示例名。
- **图 33.02 · P2 修改**　6.3 Autograd Key 处理流程（Mermaid · flowchart · [L319–335](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/02-dispatch-codepath-debug.md#L319-L335) · 16 / 9.44 px）<br>
  两个条件分支最终都计算 mm，读者容易把不建图看成不执行。把重新分发放在共同主干，旁路只画保存输入与将历史关联到输出。
- **图 33.03 · P2 保留**　9.2 无限递归（Stack Overflow）（Mermaid · flowchart · [L536–546](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/02-dispatch-codepath-debug.md#L536-L546) · 16 / 8.76 px · 浅色、深色节点需查对比度）<br>
  重复进入 AutogradCPU 与下沉到 CPU 的分叉便于定位错误。保留两条路径，在返回原键的边注明本应排除的键。

<a id="p34"></a>

### 34　常见层实现分析

**修订稿**　[常见层实现分析](../../content/pytorch/04-code-walkthrough/03-common-layers-analysis.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 调试源码

**同一层在 train 和 eval 用的是哪组均值？**

- **现状**　[L356–383](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/03-common-layers-analysis.md#L356-L383) 图注限定 track_running_stats=True，随后正文把这种行为泛化成所有推理。
- **改法**　按输入形状、持久状态、模式差异对齐四类层。BatchNorm 先算一批，再补关闭运行统计时的对照。
- **验收**　能解释为何训练用 3 而下次 eval 可用 0.3，并说出前提。　同读 [nn.Module 教程](#p12)

- **图 34.01 · P2 修改**　3.4 卷积计算流程（Mermaid · flowchart · [L202–227](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/03-common-layers-analysis.md#L202-L227) · 14.47 / 6.58 px · 浅色、深色节点需查对比度）<br>
  长函数签名占据节点，显式 pad 和卷积内部补零的区别反而难见。用 3×3 输入对照两条路径的边界值与形状，再合入共同卷积步骤。
- **图 34.02 · P2 修改**　4.5 训练模式 vs 推理模式 · BatchNorm 的均值从哪来（状态 SVG · [L356–372](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/03-common-layers-analysis.md#L356-L372) · 3 步 · 17.91 / 15.11 px）<br>
  均值变化明确，但模式切换时没有第二批输入。补一组均值远离 0.3 的输入，展示开启与关闭运行统计时选取的均值。

<a id="p35"></a>

### 35　Functional vs Module

**修订稿**　[Functional vs Module](../../content/pytorch/04-code-walkthrough/04-functional-vs-module.md) · 1 张 Mermaid

原审查 P2 · 正文 · 调试源码

**同一个线性计算，权重究竟保存在谁手里？**

- **现状**　[L110–136](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/04-functional-vs-module.md#L110-L136) 把输出列为独立参与者，随后又写一条调用链，直接使用函数的路径没有并列出现。
- **改法**　用同一组 x、weight 和 bias 对照两种写法，再检索模块的参数表。
- **验收**　两条路径都得 12，能指出谁负责保存权重。　同读 [Module 核心机制](#p23)

- **图 35.01 · P2 重绘**　4. 调用链分析 · Linear 的权重如何进入计算（时序 SVG · [L110–130](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/04-functional-vs-module.md#L110-L130) · 4 步 · 17.92 / 13.88 px）<br>
  只有模块路径，输出张量还被画成主动发送消息的对象。上路由模块取权重，下路由调用者传入，两路汇入 F.linear 并返回 12。
- **图 35.02 · P2 合并**　8. 总结（文本示意 · [L273–277](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/04-functional-vs-module.md#L273-L277)）<br>
  末尾小树重复说明模块调用函数。将持有参数和执行计算两条说明并入前图相应边，末尾只留选择条件。

<a id="p36"></a>

### 36　Module 序列化

**修订稿**　[Module 序列化](../../content/pytorch/04-code-walkthrough/05-module-serialization.md) · 1 张状态图

原审查 P1 · 正文 · 调试源码

**取到 state_dict 后再训练，字典里一定是旧权重吗？**

- **现状**　[L18–36](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/05-module-serialization.md#L18-L36) 与 [L322–342](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/05-module-serialization.md#L322-L342) 连续写收集和落盘，没在流程中体现取字典与形成独立快照的区别。
- **改法**　加入取字典、原地更新、比较副本的短例，再跟一项参数和一个持久 buffer 经过保存与恢复。
- **验收**　能区分仍共享数据的引用与已落盘结果，验证加载后的键和值。　同读 [Optimizer 基类设计](#p25)

- **图 36.01 · P1 修改**　4.4 序列化流程图 · state_dict 离开模型再装回（时序 SVG · [L322–342](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/05-module-serialization.md#L322-L342) · 4 步 · 17.92 / 13.88 px）<br>
  同一列兼作保存前字典和反序列化结果。分别标出进程内共享、文件快照与重新读入，跟踪 linear.weight 在三个时刻的值。
- **图 36.02 · P2 重绘**　5.1 state_dict 内部结构（Mermaid · graph · [L348–385](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/05-module-serialization.md#L348-L385) · 3.25 / 1.48 px）<br>
  多个带完整路径的节点挤在一起，内部元数据与常规键难区分。用小表列参数、持久 buffer 和独立元数据，标明遍历 keys 可见的项目。
- **图 36.03 · P2 保留**　5.2 torch.save 的底层格式（文本示意 · [L398–407](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/05-module-serialization.md#L398-L407)）<br>
  ZIP 目录适合等宽文本，能区分对象结构和数据。保留树形列表，在一个小模型的实际文件上核对条目，把路径前缀注明为示例。

<a id="p37"></a>

### 37　自定义 Autograd Function

**修订稿**　[自定义 Autograd Function](../../content/pytorch/04-code-walkthrough/06-custom-autograd-function.md) · 1 张 Mermaid

原审查 P1 · 正文 · 调试源码

**为什么定义了 setup_context 之后 forward 不再收 ctx？**

- **现状**　[L138–144](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/06-custom-autograd-function.md#L138-L144) 把两种写法接成先后步骤，[L274–284](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/06-custom-autograd-function.md#L274-L284) 的时序图才给出互斥分支。
- **改法**　先并列两组签名和保存位置，再用相同乘法实现验证梯度，类继承细节后置。
- **验收**　两种写法都能正确返回两个输入对应的梯度并通过 gradcheck。　同读 [Autograd 基础教程](#p11)

- **图 37.01 · P2 修改**　2. 核心类体系（文本示意 · [L22–29](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/06-custom-autograd-function.md#L22-L29)）<br>
  字符树从子类向基类展开，容易与调用方向混淆。给边标继承关系，把元类生成的反向类型另列说明。
- **图 37.02 · P1 重绘**　3.1 完整执行流程图（Mermaid · flowchart · [L123–158](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/06-custom-autograd-function.md#L123-L158) · 5.39 / 2.45 px）<br>
  forward(ctx,…) 后紧接 setup_context，可能诱导写出混用的签名。分成两条互斥入口，在上下文准备完成后合并到共同的 backward。
- **图 37.03 · P2 修改**　4.3 forward/backward/setup_context 协议时序（Mermaid · sequenceDiagram · [L260–297](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/06-custom-autograd-function.md#L260-L297) · 5.59 / 2.54 px）<br>
  分支正确，但八条生命线让保存与读取相距很远。压缩框架内部参与者，只保留调用者、前向、上下文、反向，标出保存和取回的 x、w。

<a id="p38"></a>

### 38　梯度模式与推理

**修订稿**　[梯度模式与推理](../../content/pytorch/04-code-walkthrough/07-grad-mode-and-inference.md) · 1 张状态图

原审查 P1 · 正文 · 调试源码

**何时用 no_grad，何时可以创建推理张量？**

- **现状**　[L149](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/07-grad-mode-and-inference.md#L149) 的限制针对保存供反向使用，[L286–308](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/07-grad-mode-and-inference.md#L286-L308) 的决策图简化为不能参与反向，[L177](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/07-grad-mode-and-inference.md#L177) 又用同一标量解释两种方向。
- **改法**　先对照退出上下文后的使用限制，前向 AD 放在后半，用非方阵 Jacobian 展示方向。
- **验收**　能辨别哪些运算需要保存原值，写出 JVP 和 VJP 各自输入输出维数。　同读 [Autograd 基础教程](#p11)

- **图 38.01 · P1 重绘**　4.1 反向模式 vs 前向模式 · 同一个函数，正向传播切向量或反向传播梯度（状态 SVG · [L177–193](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/07-grad-mode-and-inference.md#L177-L193) · 3 步 · 17.91 / 15.11 px）<br>
  标量例子靠换乘数产生 12 和 24，无法体现方向和形状。改用二输入单输出，正向画两个分量合成一个，反向画一个种子返回两个分量。
- **图 38.02 · P1 修改**　5.1 决策树（Mermaid · flowchart · [L286–308](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/07-grad-mode-and-inference.md#L286-L308) · 10.22 / 4.65 px · 深色节点需查对比度）<br>
  用是否追求最大性能决定模式，缺具体使用约束。首先判断输出是否需供后续求导保存，再核对前向 AD 需求，性能留给测量。

<a id="p39"></a>

### 39　Saved Tensors Hooks

**修订稿**　[Saved Tensors Hooks](../../content/pytorch/04-code-walkthrough/08-saved-tensors-hooks.md) · 1 张时序图、1 张状态图

原审查 P1 · 正文 · 调试源码

**反向要读的中间值是保存、转换还是重新计算的？**

- **现状**　[L151–167](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/08-saved-tensors-hooks.md#L151-L167) 只演示无 hook 时版本冲突，[L286–306](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/08-saved-tensors-hooks.md#L286-L306) 直接转到检查点，读者没看到 pack 与 unpack 之间留下了什么。
- **改法**　用同一中间值分别解释默认保存、钩子打包与按需重算，核对恢复的值、形状和梯度。
- **验收**　能指出反向读到哪个对象，以及哪种方案重新执行了部分前向。　同读 [自定义 Autograd Function](#p37)

- **图 39.01 · P1 重绘**　1.3 unpack() - 恢复张量 · 保存的张量在解包前发生了什么（状态 SVG · [L151–167](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/08-saved-tensors-hooks.md#L151-L167) · 3 步 · 17.91 / 15.11 px）<br>
  图名未限定普通保存路径，版本错误容易被外推到所有 hook。并排展示默认版本检查和自定义 pack 产物，明确哪个对象必须保留原值。
- **图 39.02 · P2 修改**　3.1 核心思想 · 检查点何时重新执行前向（时序 SVG · [L286–306](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/08-saved-tensors-hooks.md#L286-L306) · 4 步 · 17.92 / 13.88 px）<br>
  阶段名被当作参与者，重算范围没有具体边界。用两步函数标出保留输入、需要的激活和停止重算的位置，注明非重入示例。

<a id="p40"></a>

### 40　Boxing 和 Fallthrough

**修订稿**　[Boxing 和 Fallthrough](../../content/pytorch/04-code-walkthrough/09-boxing-and-fallthrough.md) · 2 张 Mermaid

原审查 P1 · 正文 · 调试源码

**跳过一个键和将参数装箱分别发生在哪一步？**

- **现状**　[L87](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/09-boxing-and-fallthrough.md#L87)、[L288](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/09-boxing-and-fallthrough.md#L288) 讲调用约定，[L404](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/09-boxing-and-fallthrough.md#L404) 却画出已过滤后再检查 fallthrough 的不可达分支。
- **改法**　按选键、查内核、确定实参传递方式排序，同一个 add 示例分别走两种调用约定。
- **验收**　能分别指出掩码删掉的键和需要构造 IValue 栈的条件。　同读 [Dispatcher 核心实现](#p29)

- **图 40.01 · P2 修改**　3.4 调用路径选择（Mermaid · flowchart · [L87–105](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/09-boxing-and-fallthrough.md#L87-L105) · 11.32 / 5.15 px · 深色节点需查对比度）<br>
  只有包装函数名，读者看不出转换的具体内容。在两条分支标同一组 Tensor 参数如何原样传递或放入栈，再标出结果出栈。
- **图 40.02 · P2 合并**　5.5 KernelFunction 结构图（Mermaid · classDiagram · [L288–322](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/09-boxing-and-fallthrough.md#L288-L322) · 9.67 / 4.4 px）<br>
  类图重复路径判断所需字段，同时引入大量包装类型。只将函数指针和 boxed 入口放到调用选择图的对应分支，类型细节列成表。
- **图 40.03 · P1 重绘**　6.4 Fallthrough 分发流程（Mermaid · flowchart · [L399–422](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/04-code-walkthrough/09-boxing-and-fallthrough.md#L399-L422) · 12.72 / 5.79 px · 深色节点需查对比度）<br>
  筛掉 fallthrough 键后又检查是否命中该键，虚构一条执行路径。只画候选集合、掩码过滤、取最高键，逐格演示 add 中移除 ADInplaceOrView。

<a id="p41"></a>

## 41　高级主题

**修订稿**　[高级主题](../../content/pytorch/05-advanced-topics/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**图编译、分布式训练和显存问题有共同前置条件吗？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/_index.md#L9) 链接编译与双进程例子，缺单卡显存和混合精度入口。
- **改法**　用任务表增加 CUDA 内存和精度路线，标出 CPU 可验证部分及多卡前提，无需配图。
- **验收**　从显存未释放的现象直接跳到分配器。　同读 [编译器栈概览](#p42)

<a id="p42"></a>

### 42　编译器栈概览

**修订稿**　[编译器栈概览](../../content/pytorch/05-advanced-topics/01-compiler-stack-overview.md) · 1 张 Mermaid、1 张独立 SVG

原审查 P2 · 正文 · 编译与分布式进阶

**捕获了两张图，是否意味着生成了两个 GPU 内核？**

- **现状**　[L10–32](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/01-compiler-stack-overview.md#L10-L32) 用编译计数描述自定义 observe 后端，后面的解释才说明它直接返回 graph.forward。
- **改法**　将计数含义放到示例之前，用相同函数对照捕获日志与 Inductor 输出。
- **验收**　输入 4、4、8 时累计捕获 1、1、2，能解释为何不等于内核数。　同读 [TorchDynamo 教程](#p45)

- **图 42.01 · P2 保留**　三次调用，何时复用 · 同一个函数调用三次（独立 SVG · [L12](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/01-compiler-stack-overview.md#L12) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/torch-compile.svg) · 3 步 · 23.79 / 12.04 px）<br>
  三次输入和命中结果与代码对应，静态形状条件明确。保留 A、B 与递增计数，标题标注 dynamic=False 和观测后端。
- **图 42.02 · P2 修改**　图捕获、求导、代码生成（Mermaid · flowchart · [L37–43](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/01-compiler-stack-overview.md#L37-L43) · 8 / 3.64 px）<br>
  图只有 Inductor 主线，读者难定位刚才的自定义后端。从 Dynamo 输出处分叉，分别连向 observe 返回 graph.forward 和默认代码生成。

<a id="p43"></a>

### 43　FX 图系统教程

**修订稿**　[FX 图系统教程](../../content/pytorch/05-advanced-topics/02-fx-tutorial.md) · 2 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 编译与分布式进阶

**symbolic_trace 和 Tracer.trace 返回的是同一种对象吗？**

- **现状**　[L109](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L109) 直接写两者等价，[L85–104](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L85-L104) 实际使用了带 graph 与 code 的 GraphModule。另有 [L6](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L6) 和 [L117](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L117) 的表达式切换。
- **改法**　先用同一函数分别打印返回类型，将 Graph 封装为 GraphModule 后再对照节点表和生成代码。
- **验收**　能区分 Graph 与 GraphModule，并核对生成的 forward 与 eager 输出。　同读 [Graph 和 Node 深度解析](#p44)

- **图 43.01 · P2 合并**　1. 概述（Mermaid · flowchart · [L16–38](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L16-L38) · 7.69 / 3.5 px）<br>
  总览重复编译栈通路，FX 自身的输入和输出不醒目。把 symbolic_trace 与返回的 GraphModule 合到下一张实例图。
- **图 43.02 · P1 修改**　3.2 符号追踪的工作原理 · 执行符号输入怎样记录一张 FX 图（时序 SVG · [L113–133](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L113-L133) · 4 步 · 17.91 / 13.81 px）<br>
  跟开篇承诺的表达式不同，节点类型也随之变化。改成先加一、后调用 relu 方法，标出 Proxy、节点名和依赖。
- **图 43.03 · P2 修改**　4.3 Graph、Node 与 GraphModule 的关系（Mermaid · flowchart · [L187–218](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L187-L218) · 7.79 / 3.54 px）<br>
  Graph 与生成代码连线多，缺修改后两者何时一致。用修改前后左右对照，在重新生成 forward 的连接上明确标 recompile。
- **图 43.04 · P2 修改**　5.4 用操作码理解上面的例子（Mermaid · flowchart · [L278–302](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L278-L302) · 8.94 / 4.06 px · 深色节点需查对比度）<br>
  此例确实用到六种操作码，但图只标类型，和 L270 的节点名对不上。保留拓扑，在对应类型旁标 x、param、add、linear、clamp 和返回值。
- **图 43.05 · P2 合并**　8. FX 在 torch.compile 中的角色（Mermaid · flowchart · [L396–422](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/02-fx-tutorial.md#L396-L422) · 16 / 14.41 px）<br>
  再次展示编译器栈，挤占对两种追踪入口差异的说明。链接编译概览，补一张小表比较 symbolic_trace 与 Dynamo 何时产出 FX。

<a id="p44"></a>

### 44　Graph 和 Node 深度解析

**修订稿**　[Graph 和 Node 深度解析](../../content/pytorch/05-advanced-topics/03-graph-and-node.md) · 2 张 Mermaid、1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 编译与分布式进阶

**改完一个节点，为什么还不能直接删旧节点？**

- **现状**　[L362](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L362)、[L606](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L606)、[L695](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L695) 分别演示改输入、替换 neg 和替换 relu，代码无法逐帧复验。
- **改法**　保留输入改接作前置，用 neg 改 abs 贯穿插入、替换引用、删除、lint 和重新编译。
- **验收**　删除前旧节点 users 为空，输入 2 时返回值从 −2 变成 2。　同读 [FX 图系统教程](#p43)

- **图 44.01 · P2 删除**　1. 概述（Mermaid · flowchart · [L16–29](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L16-L29) · 16 / 15.91 px · 深色节点需查对比度）<br>
  开头重复前篇从 Python 到变换后代码的通路。换成两句说明本篇只追踪节点顺序、输入关系和代码再生成。
- **图 44.02 · P1 修改**　3.2 链表结构图解（Mermaid · flowchart · [L83–104](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L83-L104) · 10.74 / 4.88 px · 深色节点需查对比度）<br>
  链表指针与计算依赖都用普通节点箭头，容易混同。横向标明前驱后继，另用弧线画跨越相邻节点的数据引用，哨兵单独表示。
- **图 44.03 · P2 合并**　4.1 opcode 总览（Mermaid · flowchart · [L139–172](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L139-L172) · 7.65 / 3.48 px · 深色节点需查对比度）<br>
  opcode 分类与 FX 入门重复，未说明 target 的类型。回链入门，局部只列这次替换操作的 op、target 和 args。
- **图 44.04 · P2 修改**　5.1 类属性定义（Mermaid · classDiagram · [L258–300](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L258-L300) · 16 / 13.68 px）<br>
  属性和方法占满类框，users 与输入节点的反向关系太弱。只画 x、neg 和 output 的输入与使用者双向联系，其余字段转表。
- **图 44.05 · P2 保留**　6.2 追踪流程图 · FX 怎样维护使用者集合（状态 SVG · [L362–378](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L362-L378) · 3 步 · 17.91 / 15.11 px）<br>
  改接输入前后 x、y 用户集合的变化清楚。保留 neg(x) 到 neg(y) 的三步，在旁边列对应的参数赋值和集合断言。
- **图 44.06 · P1 修改**　8.5 变更操作流程 · 替换 FX 节点的使用者（独立 SVG · [L606](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/03-graph-and-node.md#L606) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/torch-fx-uses.svg) · 4 步 · 22.78 / 11.53 px）<br>
  图讲 neg 换 abs，实战代码却改 relu。统一用 neg 和 abs，分帧标出 output 读取对象及旧节点用户数降到零的时机。

<a id="p45"></a>

### 45　TorchDynamo 教程

**修订稿**　[TorchDynamo 教程](../../content/pytorch/05-advanced-topics/04-dynamo-tutorial.md) · 1 张 Mermaid、2 张时序图

原审查 P1 · 正文 · 编译与分布式进阶

**显式 graph break 对默认模式和 fullgraph 各有什么影响？**

- **现状**　[L190](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L190) 以是否需要极致性能选模式，[L227](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L227) 与 [L312](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L312) 的图又未用同一段程序区分中断和整图约束。
- **改法**　先跑 sin、中断、cos 两种模式，再用实际中断日志解释。调优放在语义正确之后。
- **验收**　默认模式可返回相同结果，强制整图时能定位显式中断。　同读 [字节码分析机制](#p46)

- **图 45.01 · P2 合并**　1.1 本文在整体架构中的位置（文本示意 · [L16–18](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L16-L18)）<br>
  一行字符链混在两张架构图之间，重复说明帧钩子。将包装与首次执行的边界并入下方调用时序。
- **图 45.02 · P2 删除**　1.1 本文在整体架构中的位置（Mermaid · flowchart · [L22–30](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L22-L30) · 11.26 / 5.12 px · 深色节点需查对比度）<br>
  Dynamo 到 Inductor 的通路已见编译概览。改用回链，把本页空间留给首次捕获与中断的区别。
- **图 45.03 · P2 修改**　3.1 什么是 Eager 模式（Mermaid · flowchart · [L61–79](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L61-L79) · 8.68 / 3.95 px）<br>
  op1 等抽象标识没有对照后面的算例。用 sin 和 cos 标两次 eager 调用，旁列输入与中间结果去向。
- **图 45.04 · P1 修改**　4.2 调用链全景（Mermaid · sequenceDiagram · [L109–125](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L109-L125) · 6.02 / 2.74 px）<br>
  结束于返回可调用对象，真正执行被编译函数的时刻不明显。再画第一次带张量调用，由 Python 帧进入捕获，分隔包装期与执行期。
- **图 45.05 · P2 重绘**　5.3 模式选择决策流程（Mermaid · flowchart · [L190–204](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L190-L204) · 9.96 / 4.53 px · 深色节点需查对比度）<br>
  极致性能无法成为可判断的选项。改为首次编译预算、重复调用次数、设备限制和热态延迟的比较表。
- **图 45.06 · P1 修改**　6.1 什么是 Graph Break · 一次 graph break 分割张量计算（时序 SVG · [L227–247](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L227-L247) · 4 步 · 17.92 / 13.88 px）<br>
  捕获与运行混用箭头，第二张图没有交回最终结果。追踪 a=sin(x) 越过 Python 边界进入 cos，再返回 b，区分捕获和调用。
- **图 45.07 · P1 重绘**　7.3 fullgraph 的价值（Mermaid · flowchart · [L312–324](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/04-dynamo-tutorial.md#L312-L324) · 16 / 16 px）<br>
  整图只画成功入口，缺少与同一中断点对照的失败结果。并列同一函数的两条执行轨迹，默认分段，强制整图停在中断点。

<a id="p46"></a>

### 46　字节码分析机制

**修订稿**　[字节码分析机制](../../content/pytorch/05-advanced-topics/05-bytecode-analysis.md) · 3 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 编译与分布式进阶

**执行 x+y 再乘 2，符号栈和 FX 各增加什么？**

- **现状**　[L321–391](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L321-L391) 先铺大类图，直到 [L699](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L699) 才跟完整指令，读者需要反复回找栈与局部变量。
- **改法**　把短函数与对应 Python 版本的反汇编前移。围绕加法、赋值、乘法解释变量对象，再独立介绍副作用和中断。
- **验收**　逐步复原 z 的绑定，区分存入局部变量与新增 FX 运算。　同读 [FX 图系统教程](#p43)

- **图 46.01 · P2 修改**　1. 概述（Mermaid · flowchart · [L22–30](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L22-L30) · 10.72 / 4.87 px）<br>
  译码、符号栈和输出图只是并排节点。在一条 BINARY_OP 边上写出弹出两项、建立 add、压入代理结果。
- **图 46.02 · P2 删除**　3.1 类层次结构（Mermaid · classDiagram · [L80–117](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L80-L117) · 14.36 / 6.53 px）<br>
  复杂继承图早于第一次执行，难理解元类为何出现。用入口、分派表、处理函数三行表定位 ADD，完整层级指向源码。
- **图 46.03 · P2 修改**　3.2 核心状态（文本示意 · [L134–146](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L134-L146)）<br>
  对象树同时列出栈、局部表与指令指针，看不出执行一步后哪项变化。保留字段索引，另用 LOAD_FAST 前后两列标指针、局部变量和栈顶，注明与 OutputGraph 的关系。
- **图 46.04 · P2 修改**　3.3 主循环 - step() 和 run()（Mermaid · flowchart · [L166–182](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L166-L182) · 14.35 / 6.53 px）<br>
  step 只列控制分支，没有一次实际指令的输入输出。高亮 LOAD_FAST 与 BINARY_OP 两次循环，标注指令指针和栈顶变化。
- **图 46.05 · P2 修改**　3.5 投机执行与 Graph Break（Mermaid · sequenceDiagram · [L267–288](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L267-L288) · 12.8 / 5.82 px）<br>
  投机执行与恢复过程缺少触发位置。固定一个不可追踪操作，在相同字节码偏移处标明首次遇到、重试与交回 Python。
- **图 46.06 · P1 重绘**　4.2 类继承体系（Mermaid · classDiagram · [L321–391](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L321-L391) · 3.66 / 1.66 px）<br>
  近七十行类声明难以判断例子中的三个对象各属何类。只画 TensorVariable 对应 x、y，ConstantVariable 对应 2，其余层级放速查表。
- **图 46.07 · P2 合并**　4.3 TensorVariable - FX 图节点的桥梁 · 两个 TensorVariable 怎样产生加法节点（时序 SVG · [L414–430](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L414-L430) · 3 步 · 17.92 / 13.88 px）<br>
  加法局部时序与后面的完整执行重复。把两个 TensorVariable 转成 add 代理的细节放进逐指令图的放大行。
- **图 46.08 · P2 修改**　4.5 MutationType 系统 - 突变追踪标记（Mermaid · flowchart · [L454–466](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L454-L466) · 12.23 / 5.56 px）<br>
  按内部类型分类难以看出哪些修改最终对外可见。并列函数内新建列表和调用者传入列表的 append，标出对象来源。
- **图 46.09 · P2 修改**　5.4 compile_subgraph - 编译触发（Mermaid · flowchart · [L548–559](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L548-L559) · 16 / 8.07 px）<br>
  编译收尾步骤平铺，图执行结果和恢复 Python 状态没有分开。按生成 GraphModule、调用后端、恢复栈与变量三段标输入输出。
- **图 46.10 · P2 合并**　6.3 追踪流程（Mermaid · flowchart · [L599–618](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L599-L618) · 4.48 / 2.04 px）<br>
  重复讨论新旧对象，回放条件要来回查上一图。把是否逃逸及是否需要回放接到同一列表修改示例末端。
- **图 46.11 · P1 重绘**　7. 完整符号执行流程（Mermaid · sequenceDiagram · [L699–753](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L699-L753) · 8.51 / 3.87 px）<br>
  五条生命线跨五十多行，难以同时看见栈顶与已生成的节点。每行一条指令，固定指令、栈、局部 z、FX 四列，可逐步或静态通读。
- **图 46.12 · P2 删除**　9. 小结（Mermaid · flowchart · [L850–874](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/05-bytecode-analysis.md#L850-L874) · 6.01 / 2.73 px）<br>
  总结再画一次从帧到代码的全流程，缺少可自测结果。以两条问题收尾，让读者核对生成节点数和最终 z 引用。

<a id="p47"></a>

### 47　Guard 保护机制

**修订稿**　[Guard 保护机制](../../content/pytorch/05-advanced-topics/06-guard-mechanism.md) · 2 张 Mermaid、1 张状态图

原审查 P0 · 正文 · 编译与分布式进阶

**一个 guard 失败是否一定需要重编译？**

- **现状**　[L21](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L21) 要求检查其他条目，[L94–99](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L94-L99) 却直接回到追踪，甚至绕过限制，与 [L406–422](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L406-L422) 的复用示例冲突。
- **改法**　前移 4→8→4，统一缓存查找、所有候选失配和编译受限三种情况，后续再讲动态维度。
- **验收**　关闭动态形状且允许编译时，只需两次捕获，最后一次复用 A。　同读 [编译器栈概览](#p42)

- **图 47.01 · P1 合并**　1. 概述（文本示意 · [L25–49](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L25-L49)）<br>
  字符图把 guard 失败直接连接到重编译。删掉快捷箭头，与生命周期图共用遍历全部候选的逻辑。
- **图 47.02 · P0 重绘**　3. Guard 的生命周期（Mermaid · flowchart · [L81–101](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L81-L101) · 16 / 8.82 px）<br>
  任一失败后有两条回边，其中一条绕过上限检查。先循环查其他条目，耗尽后判断是否允许编译，只保留一条重新捕获边。
- **图 47.03 · P2 删除**　4.1 类型总览（Mermaid · graph · [L121–146](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L121-L146) · 9.23 / 4.2 px）<br>
  各组只列 Guard 名字，不能据此判断哪项会失配。改成条件、触发输入和日志线索表，首先列长度与 dtype 的变化。
- **图 47.04 · P2 修改**　6.1 架构概览（Mermaid · flowchart · [L305–329](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L305-L329) · 15.91 / 7.24 px）<br>
  创建检查逻辑的输入来源过于抽象。让局部变量 x 的形状约束贯穿构建器，指出生成的检查读取哪个值。
- **图 47.05 · P2 保留**　6.4 GuardManager 树（文本示意 · [L349–365](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L349-L365)）<br>
  缩进层级和变量路径对应，适合对照实际日志。保留等宽树，圈出本例 x 的尺寸检查，并注明哪些行经过简化。
- **图 47.06 · P2 合并**　7.1 CheckFunctionManager（Mermaid · sequenceDiagram · [L381–400](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L381-L400) · 7.89 / 3.59 px）<br>
  Manager 与 Builder 的时序重复构建图。在构建图终点补缓存条目同时持有条件与可调用结果，取消重复时序。
- **图 47.07 · P2 修改**　7.2 运行时 Guard 检查流程 · 输入条件怎样命中已有专门化（状态 SVG · [L406–422](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L406-L422) · 3 步 · 17.91 / 15.11 px）<br>
  4→8→4 已能反驳单一候选失败即重编译，但看不到检查哪些条目。增加本次匹配项和累计捕获数两行，末帧突出命中 A、总数 2。
- **图 47.08 · P1 修改**　8.2 缓存大小限制（Mermaid · flowchart · [L485–496](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L485-L496) · 16 / 7.35 px）<br>
  入口只写 Guard 失败，缺少所有适用候选都未命中的前提。显式接上查找耗尽，按固定版本验证限制计数口径，分开报错与回退。
- **图 47.09 · P2 修改**　9.3 自动动态形状（Mermaid · stateDiagram-v2 · [L556–575](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/06-guard-mechanism.md#L556-L575) · 16 / 7.91 px）<br>
  默认自动动态形状与前例强制静态条件没有分隔。在图首写 dynamic 设置，对照第三次新长度能否复用，列出约束条件。

<a id="p48"></a>

### 48　TorchInductor 概览

**修订稿**　[TorchInductor 概览](../../content/pytorch/05-advanced-topics/07-inductor-overview.md) · 1 张 Mermaid、1 张时序图

原审查 P1 · 正文 · 编译与分布式进阶

**怎样证明 sin 加一确实融合成一次循环？**

- **现状**　[L23–183](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/07-inductor-overview.md#L23-L183) 连续展示编译栈、架构与目录树，判断融合的操作排在第八节。
- **改法**　把验证融合提到开头，先看输入 FX 和输出代码，再按一次中间值是否写回追到 lowering、调度与生成。
- **验收**　能在实际生成物中指出输入读取、中间值和最终写入的位置。　同读 [Triton 代码生成](#p49)

- **图 48.01 · P2 合并**　在 torch.compile 栈中的位置（Mermaid · flowchart · [L23–61](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/07-inductor-overview.md#L23-L61) · 4.54 / 2.07 px）<br>
  大幅图重复编译器栈，只需解释 Inductor 接到什么。引用概览，局部保留 FX GraphModule 与示例输入到后端的一条边。
- **图 48.02 · P1 修改**　整体架构（Mermaid · flowchart · [L75–117](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/07-inductor-overview.md#L75-L117) · 15.53 / 7.06 px）<br>
  内部模块层次齐全，却无法跟踪一个中间结果。用同一表达式标注 FX、逐点 IR、融合调度与输出循环四个阶段。
- **图 48.03 · P2 删除**　3. 目录结构详解（文本示意 · [L136–183](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/07-inductor-overview.md#L136-L183)）<br>
  近五十行目录打断示例，阅读时难辨首选入口。缩为问题到文件的索引表，每个文件给出本文实际使用的一个符号。
- **图 48.04 · P2 修改**　编译阶段流程图（Mermaid · sequenceDiagram · [L220–251](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/07-inductor-overview.md#L220-L251) · 6.21 / 2.82 px）<br>
  时序展示编译过程，末端可调用结果的使用不够明确。在编译结果之后另画一次调用，标出编译期数据和运行期张量的分界。
- **图 48.05 · P2 修改**　IR 层级结构（Mermaid · classDiagram · [L261–299](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/07-inductor-overview.md#L261-L299) · 12.32 / 5.6 px）<br>
  IR 继承图无法说明本例为何能合并迭代。以 pointwise 和 reduction 为例，在类型旁写迭代域与归约轴，链接调度判据。

<a id="p49"></a>

### 49　Triton 代码生成

**修订稿**　[Triton 代码生成](../../content/pytorch/05-advanced-topics/08-triton-codegen.md) · 1 张状态图

原审查 P0 · 正文 · 编译与分布式进阶

**怎样实际运行一个 Triton 内核并验证尾块正确？**

- **现状**　[L424–438](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/08-triton-codegen.md#L424-L438) 标为手动运行，[L430](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/08-triton-codegen.md#L430) 的 from /tmp/... import 无法通过 Python 语法检查，即便填入真实路径也不行。
- **改法**　直接复用 L320 定义的 fused_add_relu_kernel，补齐依赖与输入。另列生成代码的真实加载方式或标为示意。
- **验收**　语法检查通过，在支持设备上用非整块长度与 eager 逐项比对。　同读 [TorchInductor 概览](#p48)

- **图 49.01 · P1 重绘**　主流程 · 把一次融合逐元素操作写成 kernel（时序 SVG · [L67–87](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/08-triton-codegen.md#L67-L87) · 4 步 · 17.92 / 13.88 px）<br>
  时序以双输入乘加举例，后面完整内核换成单输入加一和 ReLU，末块也未画出。沿用后者，N=10、每组 4 个位置，最后两格标为屏蔽。

<a id="p50"></a>

### 50　分布式训练概览

**修订稿**　[分布式训练概览](../../content/pytorch/05-advanced-topics/09-distributed-overview.md) · 1 张 Mermaid、1 张时序图、2 张状态图

原审查 P0 · 正文 · 编译与分布式进阶

**集合通信由谁参加，每个 rank 最后持有什么？**

- **现状**　[L412–420](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/09-distributed-overview.md#L412-L420) 只画 GPU0 发送和计算，与 DDP 和 FSDP 篇 [L57–93](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/10-ddp-fsdp.md#L57-L93) 的三方状态不符。CPU 验证又在末尾。
- **改法**　先跑两个 Gloo 进程，分清本地与规约后梯度，再按三个 rank 解释分片与临时展开。
- **验收**　两个进程各得到 1.5，并能列出三方 all-gather 后的完整权重。　同读 [DDP 和 FSDP 实现](#p51)

- **图 50.01 · P2 重绘**　并行策略对比（Mermaid · flowchart · [L23–65](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/09-distributed-overview.md#L23-L65) · 3.29 / 1.49 px）<br>
  多种并行的框图没有共同的切分对象。用相同两层、两批数据，分别在数据、层和张量维度上画切线。
- **图 50.02 · P2 修改**　整体架构（Mermaid · flowchart · [L73–122](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/09-distributed-overview.md#L73-L122) · 6.48 / 2.95 px）<br>
  API 和各后端之间连线过多，双进程 CPU 路线难找。高亮 DDP 到进程组再到 Gloo 的调用，其余设备后端另列。
- **图 50.03 · P2 修改**　init_process_group 流程（Mermaid · sequenceDiagram · [L247–272](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/09-distributed-overview.md#L247-L272) · 7.37 / 3.35 px）<br>
  单个调用者无法表现初始化为何要等待其他 rank。加 rank 0、1 两列和共享会合信息，标出两边进入通信的时机。
- **图 50.04 · P2 修改**　六种基本操作 · DDP 把本地梯度规约为平均值（状态 SVG · [L280–296](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/09-distributed-overview.md#L280-L296) · 3 步 · 17.91 / 15.11 px）<br>
  图假设权重初值为 1 并更新至 0.85，文末代码只验证梯度。分清代码已覆盖的 1.5 与额外手算的更新，或同步补初始化与 SGD 断言。
- **图 50.05 · P1 重绘**　DDP 原理（Mermaid · flowchart · [L358–394](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/09-distributed-overview.md#L358-L394) · 11.46 / 5.21 px）<br>
  数据 batch 节点没有连到前向，中央平均节点像一个参数服务器。把每份数据接本地副本，以横跨所有 rank 的规约带连接各自梯度和更新。
- **图 50.06 · P0 重绘**　FSDP 原理（Mermaid · sequenceDiagram · [L398–427](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/09-distributed-overview.md#L398-L427) · 14.71 / 6.69 px）<br>
  只让 GPU0 前反向并向其他设备发单向消息，掩盖了集合通信。三列各画分片、共同展开、各自计算、梯度规约分片，与下篇标记一致。

<a id="p51"></a>

### 51　DDP 和 FSDP 实现

**修订稿**　[DDP 和 FSDP 实现](../../content/pytorch/05-advanced-topics/10-ddp-fsdp.md) · 2 张状态图、1 张时间轴、1 张独立 SVG

原审查 P1 · 正文 · 编译与分布式进阶

**哪些梯度到齐后可以开始一桶通信？**

- **现状**　[L23–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/10-ddp-fsdp.md#L23-L47) 只示范容量分组，标题强调就绪顺序，后文切换三 rank 图和两卡运行，缺对应关系。
- **改法**　用一个后就绪的梯度说明等待原因，再对照通信顺序。明确三 rank 仅供手算和两卡代码的映射。
- **验收**　能指出哪个梯度决定桶就绪，并区分 FSDP1 展平和按组展开。　同读 [分布式训练概览](#p50)

- **图 51.01 · P1 重绘**　DDP 的就绪顺序与通信（Mermaid · flowchart · [L23–47](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/10-ddp-fsdp.md#L23-L47) · 16 / 8.8 px）<br>
  容量 11 与 25 MB 已标出，但没有时间或就绪信号。保留分桶例子，另加梯度就绪与规约时间轴，标出最后一个依赖和可重叠计算。
- **图 51.02 · P2 保留**　FSDP 在通信与计算之间展开权重 · FSDP 按需展开一组参数（状态 SVG · [L57–73](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/10-ddp-fsdp.md#L57-L73) · 3 步 · 17.91 / 15.11 px）<br>
  A、B、C 与三行 rank 清楚呈现暂时展开再分片。保留原图，将 reshard_after_forward=True 置于常驻图注，供概览引用。
- **图 51.03 · P2 修改**　FSDP 在通信与计算之间展开权重 · 反向把梯度交回参数持有者（状态 SVG · [L77–93](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/10-ddp-fsdp.md#L77-L93) · 3 步 · 17.91 / 15.11 px）<br>
  各自贡献直接变成归约结果，看不出同一列如何组合。单独高亮 g0A、g1A、g2A 汇集到 rank 0 的 gA，注明归约约定。
- **图 51.04 · P2 保留**　FSDP1 中多个参数如何存入 FlatParameter · FSDP1 如何把两个参数切成三片（独立 SVG · [L165](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/10-ddp-fsdp.md#L165) · [图源](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/assets/images/mechanisms/torch-fsdp-flat.svg) · 3 步 · 22.78 / 11.52 px）<br>
  六个标量分给三个 rank，展平切分的边界可追踪。保留原参数和偏移，图题常驻 FSDP1、相同 dtype 与忽略 padding 的假设。

<a id="p52"></a>

### 52　CUDA 内存管理教程

**修订稿**　[CUDA 内存管理教程](../../content/pytorch/05-advanced-topics/11-cuda-memory-tutorial.md) · 1 张 Mermaid、1 张状态图

原审查 P1 · 正文 · 编译与分布式进阶

**del x 后 allocated 降了，为什么 reserved 没有降？**

- **现状**　[L119–135](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/11-cuda-memory-tutorial.md#L119-L135) 展示缓存块复用，[L147–159](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/11-cuda-memory-tutorial.md#L147-L159) 讨论归还系统，缺两项统计在同一过程中如何变化。
- **改法**　让分配、释放引用、复用和清缓存共用一段脚本，限定同设备、同流及无其他引用，给实测读数位置。
- **验收**　能区分活跃张量占用与分配器保留量，无需假定每次获得相同地址。　同读 [Storage 和内存分配](#p16)

- **图 52.01 · P2 修改**　2.1 设备内存 vs 主机内存（Mermaid · graph · [L20–39](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/11-cuda-memory-tutorial.md#L20-L39) · 14.66 / 6.67 px）<br>
  张量节点实际写的是 torch.device，设备描述与持有数据的对象混淆。画 x_cpu 和 x_gpu 两份数据，用箭头标明复制方向及对象所在设备。
- **图 52.02 · P1 修改**　3.2 缓存分配器工作原理 · 同一设备块怎样被下一次分配复用（状态 SVG · [L119–135](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/11-cuda-memory-tutorial.md#L119-L135) · 3 步 · 17.91 / 15.11 px）<br>
  图只显示块归谁，不能解释监控数字为何不同步。并列 allocated 与 reserved 两行趋势，分开显示释放引用和释放闲置缓存。

<a id="p53"></a>

### 53　混合精度训练

**修订稿**　[混合精度训练](../../content/pytorch/05-advanced-topics/12-amp-mixed-precision.md) · 1 张 Mermaid、1 张状态图、1 张独立 SVG

原审查 P1 · 正文 · 编译与分布式进阶

**梯度缩放何时改变数值，何时会跳过参数更新？**

- **现状**　[L40–51](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/12-amp-mixed-precision.md#L40-L51) 把 unscale 连到转 FP32，[L249–268](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/12-amp-mixed-precision.md#L249-L268) 又从两步示例切到 2000 步，易混淆精度、缩放和默认设置。
- **改法**　沿一次更新分别记录 dtype、缩放倍数和是否执行 step，解释 FP16 示例与 BF16 路径的适用条件。
- **验收**　可复算 8→8→16→8，并指出最后一步跳过更新。　同读 [数据类型与设备](#p17)

- **图 53.01 · P1 重绘**　1.2 混合精度训练架构（Mermaid · flowchart · [L27–58](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/12-amp-mixed-precision.md#L27-L58) · 5.89 / 2.68 px）<br>
  用一条转换箭头同时表达缩放和精度改变。横轴按前向、反向、反缩放及更新排列，分行标注算子精度、参数梯度类型和缩放倍数。
- **图 53.02 · P1 修改**　2.2 Autocast 类型提升规则（Mermaid · graph · [L102–133](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/12-amp-mixed-precision.md#L102-L133) · 12.16 / 5.53 px · 深色节点需查对比度）<br>
  按算子用途直接归类精度，没有写设备、目标类型与策略范围。固定 CUDA FP16 示例，按该版列表核对代表算子，补未命中策略的出口。
- **图 53.03 · P2 修改**　3.1 为什么需要梯度缩放（Mermaid · flowchart · [L185–204](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/12-amp-mixed-precision.md#L185-L204) · 7.25 / 3.29 px · 深色节点需查对比度）<br>
  缩放倍数写死为 2 的 16 次方，后续状态板另用 8。统一用 scale 变量，示例代入 8，标出恢复原尺度后才可裁剪。
- **图 53.04 · P2 保留**　3.3 动态缩放因子调整 · GradScaler 如何跳过溢出的更新（状态 SVG · [L244–264](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/12-amp-mixed-precision.md#L244-L264) · 4 步 · 17.91 / 15.11 px）<br>
  有限步数与跳过更新已有清晰状态变化。保留教学数字，将 growth_interval=2 与默认配置的区别放在图外常驻说明。
- **图 53.05 · P2 修改**　5.1 格式对比（文本示意 · [L307–311](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/05-advanced-topics/12-amp-mixed-precision.md#L307-L311)）<br>
  数字标出了位数，三个字段却没有同尺度，容易把范围与精度混同。用每位一格的色带比较 32、16、16 位，框出 FP32 和 BF16 同样的指数位数，另标有效尾数差异。

<a id="p54"></a>

## 54　附录

**修订稿**　[附录](../../content/pytorch/appendix/_index.md) · 文字导航

原审查 P2 · 章节入口 · 选读与导航

**按问题找文章和按符号查代码分别去哪？**

- **现状**　[L9](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/_index.md#L9) 只强调源码地图、阅读路线和公开 API，未直接指向术语表。
- **改法**　在现有文字加术语表与主题索引链接即可，无需配图。
- **验收**　可按术语、函数名或学习目标进入相应页面。　同读 [阅读指南](#p55)

<a id="p55"></a>

### 55　阅读指南

**修订稿**　[阅读指南](../../content/pytorch/appendix/01-reading-guide.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**编译推理这条路线学到哪一步算掌握？**

- **现状**　[L8–15](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/01-reading-guide.md#L8-L15) 列出四条路线，末段突然引入导出，缺学习结果和分支条件。
- **改法**　给表格加一列终点任务，将导出并入部署问题的延伸文字，无需图。
- **验收**　编译路线能验证捕获次数，且知道什么场景另查 export。　同读 [PyTorch](#p01)

<a id="p56"></a>

### 56　主题索引

**修订稿**　[主题索引](../../content/pytorch/appendix/02-module-reference.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**同一主题的教程和源码走读怎么选？**

- **现状**　[L8–31](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/02-module-reference.md#L8-L31) 按目录再列文章，读者难比较基础教程与内部机制。
- **改法**　保留可搜索的文字目录，同一主题并列教程、机制和调试链接，无需配图。
- **验收**　查询 Autograd 能分辨学用法与查调度的入口。　同读 [代码地图](#p58)

<a id="p57"></a>

### 57　术语表

**修订稿**　[术语表](../../content/pytorch/appendix/03-glossary.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**Autograd、Backward 和图中的节点分别指什么？**

- **现状**　[L8–28](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/03-glossary.md#L8-L28) 按字母分散定义，短解释没有把系统、调用和执行对象联系起来。
- **改法**　保留字母索引，给相近术语加互链与一个对应 API，短文字足够。
- **验收**　能从 Backward 跳到引擎调试并找到调用示例。　同读 [核心概念速览](#p06)

<a id="p58"></a>

### 58　代码地图

**修订稿**　[代码地图](../../content/pytorch/appendix/04-code-map.md) · 正文与表格

原审查 P1 · 附录 · 按需查阅

**TensorImpl 的形状信息到底存在哪个字段？**

- **现状**　[L60–65](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/04-code-map.md#L60-L65) 写独立的 sizes_ 和 strides_，与 TensorImpl 篇 [L102](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/02-fundamentals/01-tensorimpl-deep-dive.md#L102) 的 sizes_and_strides_ 不符，复制字段名难以定位。
- **改法**　按固定版本核对成员和符号，把简化布局标成示意，优先链接真正维护定义的篇目。
- **验收**　按文中符号搜索能到对应声明，能分开访问接口与存储成员。　同读 [TensorImpl 深度解析](#p15)

- **图 58.01 · P2 修改**　源码仓库结构（文本示意 · [L12–41](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/04-code-map.md#L12-L41)）<br>
  树形目录适合查路径，但层级过长且 torch/csrc 单列易与 torch 并列误读。归回同一父目录并缩到使用者常查的入口。
- **图 58.02 · P2 修改**　2. Autograd（自动微分）（文本示意 · [L84–88](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/04-code-map.md#L84-L88)）<br>
  梯度开关、变量实现和引擎文件用箭头连成调用关系。按职责、符号与路径列成表，避免将概念索引当运行栈。
- **图 58.03 · P1 修改**　2. Autograd（自动微分）（文本示意 · [L91–96](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/04-code-map.md#L91-L96)）<br>
  字符调用链跳过若干绑定，难确认实际断点。按反向走读核对绑定函数，显式标出 Python 到原生引擎的边界。

<a id="p59"></a>

### 59　参考资源

**修订稿**　[参考资源](../../content/pytorch/appendix/05-references.md) · 正文与表格

原审查 P2 · 附录 · 按需查阅

**查看公开参数和检查内部实现是否应该查同一来源？**

- **现状**　[L6–14](https://github.com/SuperMarioYL/inference-cookbook/blob/260ba427a1e285140d92eaeefdc616ea3564b4bc/content/pytorch/appendix/05-references.md#L6-L14) 已区分公开文档与源码，但生成文件的查找只留末句。
- **改法**　在资源表补生成注册文件对应的输入与本地查找步骤，现有表足够。
- **验收**　可从一个算子找到公开签名及构建时生成它的来源。　同读 [代码导航技巧](#p08)
