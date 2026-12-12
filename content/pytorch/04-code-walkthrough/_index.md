---
title: "代码走读"
linkTitle: "代码走读"
weight: 4
description: >
  跟踪关键代码路径，调试和理解 PyTorch 内部执行流程
---

| 手头的现象 | 最小调用 | 从这里开始 |
| --- | --- | --- |
| 反向卡在共享节点 | loss.backward() | [检查依赖计数](/pytorch/04-code-walkthrough/01-backward-codepath-debug/) |
| 矩阵乘用了哪条路径 | torch.mm(a,b) | [检查注册与日志](/pytorch/04-code-walkthrough/02-dispatch-codepath-debug/) |
| 恢复后数值不符 | load_state_dict | [区分引用和快照](/pytorch/04-code-walkthrough/05-module-serialization/) |
| 自定义梯度不对 | MyFunc.apply | [用 gradcheck 检验](/pytorch/04-code-walkthrough/06-custom-autograd-function/) |
