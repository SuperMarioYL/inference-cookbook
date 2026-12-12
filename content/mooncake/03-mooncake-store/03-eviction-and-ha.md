---
title: "驱逐与高可用"
weight: 3
description: "用读租约、持有者心跳和 leader 租约对照驱逐、失联与主服务切换。"
---

昨天写入 K，今天同一个客户端却读不到。先查 K 的哪份副本消失了。内存压力驱逐、持有者断开、Master 故障切换都可能改变观察结果，但需要检查的证据不同。

## 读租约约束候选集合

设同一租户有两个内存对象 A、B，当前都没有 pin 或其他保护。A 最近刚被读取，B 的读租约已到期。本例假设只需要回收一份对象，且没有额外的 SSD 落盘条件。

{{< stateboard >}}
title: "进入候选与真正释放之间"
rows: ["对象", "租约", "回收状态"]
steps:
  - title: "达到水位"
    detail: "两个对象都占内存，A 仍处于读保护期。"
    cells: [["A", "B"], ["有效", "到期"], ["保留", "候选"]]
    focus: [[1, 0], [2, 1]]
  - title: "本轮回收 B"
    detail: "假设本轮选择 B。这里移除的是 B 的这份内存副本。"
    cells: [["A", "B"], ["有效", "到期"], ["保留", "已释放"]]
    focus: [[2, 1]]
  - title: "A 的租约到期"
    detail: "A 已不受这份租约保护。如果没有进一步压力，它仍可留在原位。"
    cells: [["A", "B"], ["到期", "·"], ["仍驻留", "已释放"]]
    focus: [[1, 0], [2, 0]]
{{< /stateboard >}}

查看 [`EvictNamespaceMemory` 所在的驱逐实现](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/eviction/evictor.cpp)时，先查全局水位和租户预算，再看对象状态、pin、读租约及后台任务。启用 SSD 时，内存副本被回收不代表所有介质都没有对象，需核对读回和落盘配置。

## 持有者失联后的位置变化

{{< trace >}}
title: "K 在 B、C 两个段均有副本"
actors: ["持有者 B", "存活监控", "Master", "读取者"]
steps:
  - from: 0
    to: 1
    label: "发送心跳"
    detail: "正常时 B、C 的内存副本都可被定位。"
  - from: 1
    to: 2
    label: "通知 B 离场"
    detail: "B 失联并超过部署配置的判定窗口后，开始处理它挂载的段。"
  - from: 3
    to: 2
    label: "重新查询 K"
    detail: "旧地址不应当作一直有效的承诺。"
  - from: 2
    to: 3
    label: "仅返回 C"
    detail: "假设 C 的句柄仍有效。若 B 是唯一持有者，读者可能不再得到可用位置。"
{{< /trace >}}

沿[客户端离场](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/mooncake-store/src/client_offboarding.cpp)和[段状态](/mooncake/03-mooncake-store/05-segment-replica/)追踪。若只看到 Master 在线，不能推断持有字节的进程也在线。

## 高可用切换需要恢复什么

以下假设部署使用 etcd 协调领导权，具体的控制面后端、元数据恢复与持久化能力按[部署配置](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/deployment/mooncake-store-deployment-guide.md)核对。

{{< stateboard >}}
title: "换了 leader，旧对象就能读吗"
rows: ["领导键", "元数据", "对象 K"]
steps:
  - title: "原服务在线"
    detail: "M1 是当前 leader，读者此前能从持有者 C 取回 K。"
    cells: [["M1"], ["已加载"], ["可读"]]
    focus: [[0, 0]]
  - title: "领导租约失效"
    detail: "领导键释放后，其他候选可以竞争。该租约用于控制面选主，与对象的读租约用途不同。"
    cells: [["空"], ["待恢复"], ["待核实"]]
    focus: [[0, 0], [2, 0]]
  - title: "新 leader 接管"
    detail: "M2 取得领导权，还需确认对象记录和持有者挂载状态。"
    cells: [["M2"], ["恢复中"], ["待核实"]]
    focus: [[0, 0], [1, 0]]
  - title: "重新验证"
    detail: "假设记录已恢复且 C 仍可用。再次读回固定字节并对比，才确认本次恢复成功。"
    cells: [["M2"], ["已恢复"], ["字节一致"]]
    focus: [[2, 0]]
{{< /stateboard >}}

可以用[独立读者实验](/mooncake/10-deployment/01-deployment-guide/)中的 `manual-v1` 建立对照。仅持有易失 DRAM 副本的进程退出，和保留该进程、只切换控制服务，是两个不同实验。分别记录副本列表、实际内容和恢复耗时。
