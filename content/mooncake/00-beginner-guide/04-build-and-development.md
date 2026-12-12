---
title: "编译与开发指南"
weight: 4
description: "按目标构建可调试的 Master，核对 CMake 配置、Python 绑定和可运行的测试。"
---

如果只想跑[单机对象读写](/mooncake/00-beginner-guide/03-quick-start-tutorial/)，符合平台要求的 wheel 就够了。需要调试 Master、核实某个编译开关或构建 P2P 组件时，再从源码开始。以下操作面向专用 Linux 构建环境，基线为 v0.3.14。

## 先得到可调试的 Master

上游[构建指南](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/getting_started/build.md)的推荐环境包括 Ubuntu 22.04 LTS 或更新版本、CMake 3.20.x 与 GCC 9.4 或更新版本。`dependencies.sh` 会安装系统包、准备子模块并安装 Go，先阅读脚本并确认目标环境适合修改。依赖已经准备好时，可直接从配置步骤开始。

```bash
git clone --branch v0.3.14 --depth 1 https://github.com/kvcache-ai/Mooncake.git
cd Mooncake
git describe --tags --always
sudo bash dependencies.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --target mooncake_master --parallel
find build -type f -name mooncake_master -print
```

最后一条命令给出本次生成的可执行文件。在这个 checkout 内调试时优先使用此路径。若终端此前安装过 wheel，直接输入 `mooncake_master` 可能运行另一个版本。用 `command -v mooncake_master` 对照，避免用错断点。

## 从构建目标反查依赖

| 目标 | 在哪里检查 | 怎样确认 |
|---|---|---|
| Master 和 Store | 顶层 CMake 与 mooncake-store 子目录 | 可执行文件存在，使用它跑一次固定 key 的 put/get |
| GPU 与显存段 | 对应平台的 CUDA 工具链、设备运行库、构建开关 | 对照构建缓存及内存注册结果，不能只查驱动可见性 |
| P2P Store | `WITH_P2P_STORE` 和该模块的 go.mod | 检查模块声明的 Go 要求，再运行其测试 |
| Conductor | `WITH_CONDUCTOR` | 启动索引进程后进行空索引查询 |
| Python 绑定 | 当前解释器和安装的扩展位置 | 在调用脚本所用的环境执行下方导入检查 |

```bash
cmake -LA -N build | grep -E 'WITH_(TE|STORE|P2P_STORE|CONDUCTOR)|USE_(CUDA|TENT|VRAM_SEGMENT)'
find mooncake-p2p-store -name go.mod -exec grep -H '^go ' {} +
python3 -c 'import mooncake.store as store; print(store.__file__)'
```

只编译 `mooncake_master` 不会替当前解释器安装扩展。若目的是同时看客户端和服务端的 C++ 断点，按[上游构建与安装方式](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/getting_started/build.md)准备同版客户端，再看[分进程调试](/mooncake/03-mooncake-store/06-code-debug-traces/)。Docker 构建时也要在最终运行镜像内核对导入路径，构建阶段安装的库未必随产物复制过去。

## 运行哪些测试

用不同的构建目录隔离不同设备选项。在完成相应测试目标编译后，先列出已登记的测试，再筛选本次变更有关的用例。若列表为空，先查构建配置和测试目标，不能把空列表当成功。

```bash
ctest --test-dir build -N
ctest --test-dir build -R 'store|transfer_engine' --output-on-failure
```

部分测试依赖硬件、服务或特定拓扑。检查 [Store 的三进程实验](/mooncake/10-deployment/01-deployment-guide/)时只需它列出的组件。判断实际传输速率则另做[独立基准](/mooncake/09-performance/01-benchmarking/)。
