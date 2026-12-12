---
title: "术语表与缩略词"
weight: 1
description: "按组件、传输、容量与推理机制查阅术语，区分 segment、对象与副本。"
---

遇到一个名词先看它归哪个组件持有。例如，Store 中一个对象的 key、承载副本的 segment 和读端使用的本地指针属于三种不同的标识。

## 组件与职责 {#components}

| 名称 | 本栏含义 | 继续阅读 |
|---|---|---|
| Prefill / Decode | 前者读取提示并建立缓存，后者利用已有上下文继续生成。两类角色可以分开部署 | [阶段与缓存](/mooncake/00-beginner-guide/02-core-concepts/) |
| KV Cache | 每层注意力保留的键和值张量 | [按 token 估算](/mooncake/01-overview/02-prerequisites/) |
| Mooncake Store | 按租户和对象键管理副本。Master 持有描述，存储节点持有数据 | [对象生命周期](/mooncake/03-mooncake-store/02-master-service/) |
| Transfer Engine | 按地址和长度移动数据，可走 TCP、RDMA 等路径 | [不依赖 RDMA 的例子](/mooncake/08-integration/03-python-api-overview/) |
| TENT | Transfer Engine NEXT，按拓扑和运行状态选择后端与路径 | [切片选路](/mooncake/05-tent/01-design-overview/) |
| Conductor | 按引擎和 Store 事件维护前缀索引，供上层路由器查询 | [按层覆盖](/mooncake/02-architecture/03-conductor-scheduler/) |
| P2P Store | 通过分片与目录分发多段模型数据的独立组件 | [检查点布局](/mooncake/06-p2p-store/01-overview-and-api/) |

## 传输与内存 {#transport}

| 名称 | 读代码时怎样识别 |
|---|---|
| Store segment | 持有者挂载的存储区，Master 可从中分配副本位置 |
| TE segment | 对端可寻址的传输资源，配合访问描述和地址范围使用 |
| Replica | 一份对象副本。已分配和已完成是不同状态，只有满足可读条件的描述才能用于读取 |
| Lease | 在一定时间内保护正在读取的对象，过期后能否驱逐还要结合其他保护 |
| Batch / task / slice | 一批传输包含多个任务，一个任务可能再分成多个切片 |
| Rail | 一条可用网络通路，完成速度还受排队和当前负载影响 |
| HBM / DRAM / SSD | 常见设备显存、主机内存与存储介质，具体容量与带宽取决于设备配置 |

### RDMA 核心术语

| 英文术语 | 中文翻译 | 缩写 | 解释 |
|---------|---------|------|------|
| Remote Direct Memory Access | 远程直接内存访问 | RDMA | 让网卡直接访问符合条件的注册内存，仍需控制与同步 |
| Queue Pair | 队列对 | QP | RDMA 通信的基本单元，包含发送队列和接收队列 |
| Completion Queue | 完成队列 | CQ | 存储 RDMA 操作完成事件的队列 |
| Work Request | 工作请求 | WR | 描述 RDMA 操作的数据结构 (Read/Write/Send) |
| Memory Region | 内存区域 | MR | 注册给网卡的地址范围，远端访问还需满足相应权限 |
| Local Key | 本地密钥 | lkey | 用于本地访问 MR 的密钥 |
| Remote Key | 远程密钥 | rkey | 用于远程访问 MR 的密钥 |
| Scatter-Gather Entry | 分散聚集条目 | SGE | 描述内存缓冲区位置和长度的结构 |

### RDMA 操作类型

| 英文术语 | 中文翻译 | 解释 |
|---------|---------|------|
| RDMA Read | RDMA 读 | 从远程节点读取数据到本地，单边操作 |
| RDMA Write | RDMA 写 | 将本地数据写入远程节点，单边操作 |
| RDMA Send/Recv | RDMA 发送/接收 | 双边通信操作，需要接收方配合 |
| GPU Direct RDMA | GPU 直接 RDMA | 可直接在 GPU 显存和 RDMA NIC 间传输数据 |

### 网络拓扑术语

| 英文术语 | 中文翻译 | 缩写 | 解释 |
|---------|---------|------|------|
| Top-of-Rack Switch | 机架顶部交换机 | ToR | 连接同机架内所有节点的交换机 |
| Spine Switch | 主干交换机 | - | 连接多个 ToR 交换机的上层交换机 |
| Leaf-Spine Topology | 叶脊拓扑 | - | 数据中心常用的二层网络拓扑结构 |
| Network Interface Card | 网络接口卡 | NIC | 物理网络硬件，RDMA NIC 支持 RDMA 协议 |
| InfiniBand | InfiniBand | IB | 高性能 RDMA 网络协议，常见于 HPC 场景 |
| RoCE | RDMA over Converged Ethernet | RoCE | 基于以太网的 RDMA 协议 (RoCE v2 为主流) |

## 服务指标 {#metrics}

### 性能指标

| 英文术语 | 中文翻译 | 缩写 | 解释 |
|---------|---------|------|------|
| Service Level Objective | 服务等级目标 | SLO | 系统需满足的性能指标 (如延迟、可用性) |
| Time Between Tokens | 每 Token 间隔时间 | TBT | Decode 阶段生成相邻两个 Token 的时间间隔 |
| Time To First Token | 首 Token 时间 | TTFT | 从请求提交到返回首个 Token 的时间，还可能包含排队和传输等待 |
| Throughput | 吞吐量 | - | 单位时间内系统处理的请求数 (req/s) 或 Token 数 (tokens/s) |
| Latency | 延迟 | - | 请求从提交到完成的时间 |
| P50/P95/P99 Latency | 延迟分位数 | - | 50%/95%/99% 请求的延迟不超过该值 |
| Effective Request Capacity | 有效请求容量 | - | 在满足 SLO 约束下系统能处理的最大请求量 |

### 资源指标

| 英文术语 | 中文翻译 | 解释 |
|---------|---------|------|
| GPU Utilization | GPU 利用率 | GPU 计算单元的使用率 (0-100%) |
| Memory Bandwidth | 内存带宽 | 内存读写速度 (GB/s) |
| Network Bandwidth | 网络带宽 | 网络传输速度 (Gbps) |
| Queue Length | 队列长度 | 等待处理的请求数 |
| Compute-bound | 计算受限 | 性能瓶颈在 GPU 计算能力 |
| Memory-bound | 内存受限 | 性能瓶颈在显存带宽 |

网络线速常用 Gbit/s，应用带宽常用 GB/s。1 GB 为 10⁹ 字节，1 GiB 为 2³⁰ 字节。计算链路下界前应统一分子与分母的单位。[基准测试](/mooncake/09-performance/01-benchmarking/)

## 模型与推理

### 模型架构

| 英文术语 | 中文翻译 | 缩写 | 解释 |
|---|---|---|---|
| Transformer | Transformer | — | 基于 Self-Attention 的神经网络架构 |
| Self-Attention | 自注意力 | — | Transformer 的核心机制，计算序列内 Token 间关系 |
| Multi-Head Attention | 多头注意力 | MHA | 并行计算多组 Attention，增强表达能力 |
| Grouped Query Attention | 分组查询注意力 | GQA | 减少 KVCache 显存占用的 Attention 变体 |
| Mixture of Experts | 混合专家模型 | MoE | 由多个专家子网络组成的模型架构 |
| Expert Parallelism | 专家并行 | EP | 将 MoE 的不同 Expert 分布到不同节点 |

### 推理优化

| 英文术语 | 中文翻译 | 解释 |
|---------|---------|------|
| Continuous Batching | 连续批处理 | 动态组合不同长度的请求进行批量推理 |
| Paged Attention | 分页注意力 | 将 KVCache 分页管理，减少显存碎片 |
| FlashAttention | FlashAttention | 优化 Attention 计算的内存访问模式 |
| Speculative Decoding | 推测解码 | 用小模型预测多个 Token，大模型验证 |
| Prefix Caching | 前缀缓存 | 缓存共享的 Prompt 前缀，避免重复计算 |

## 缩略词速查表 {#terms}

| 缩写 | 全称 | 中文 |
|------|------|------|
| API | Application Programming Interface | 应用程序接口 |
| CQ | Completion Queue | 完成队列 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构 |
| DRAM | Dynamic Random Access Memory | 动态随机存取内存 |
| EP | Expert Parallelism | 专家并行 |
| GQA | Grouped Query Attention | 分组查询注意力 |
| HA | High Availability | 高可用性 |
| HBM | High Bandwidth Memory | 高带宽内存 |
| HPC | High Performance Computing | 高性能计算 |
| IB | InfiniBand | InfiniBand 网络协议 |
| KV | Key-Value | 键值 |
| LFU | Least Frequently Used | 最少使用频率 |
| LLM | Large Language Model | 大语言模型 |
| LRU | Least Recently Used | 最近最少使用 |
| MHA | Multi-Head Attention | 多头注意力 |
| MoE | Mixture of Experts | 混合专家模型 |
| MPI | Message Passing Interface | 消息传递接口 |
| MR | Memory Region | 内存区域 |
| NIC | Network Interface Card | 网络接口卡 |
| NVMe | Non-Volatile Memory Express | 非易失性内存主机控制器接口 |
| P/D | Prefill-Decode | 预填充-解码 |
| P2P | Peer-to-Peer | 点对点 |
| P99 | 99th Percentile | 99 分位数 |
| QP | Queue Pair | 队列对 |
| RDMA | Remote Direct Memory Access | 远程直接内存访问 |
| RoCE | RDMA over Converged Ethernet | 融合以太网 RDMA |
| RPC | Remote Procedure Call | 远程过程调用 |
| SGE | Scatter-Gather Entry | 分散聚集条目 |
| SLO | Service Level Objective | 服务等级目标 |
| SSD | Solid State Drive | 固态硬盘 |
| TBT | Time Between Tokens | 每 Token 间隔时间 |
| TCP | Transmission Control Protocol | 传输控制协议 |
| TE | Transfer Engine | 传输引擎 |
| TENT | Transfer Engine NEXT | 新一代传输引擎 |
| ToR | Top-of-Rack | 机架顶部 (交换机) |
| TTL | Time To Live | 生存时间 |
| TTFT | Time To First Token | 首 Token 时间 |
| VRAM | Video Random Access Memory | 显存 |
| WR | Work Request | 工作请求 |

[固定版本接口目录](https://github.com/kvcache-ai/Mooncake/tree/v0.3.14/docs/source/api-reference) · [FAST ’25 论文](https://www.usenix.org/conference/fast25/presentation/qin)
