---
title: "工厂怎样找到实际的 Store"
description: "区分 Python Store 名、原生管线组合名和库依赖，用错误出现的位置判断失败阶段。"
weight: 2
---

从示例配置 `ucm_connector_name: UcmPipelineStore` 开始。第一层工厂根据名字找到 Python 类，第二层 builder 再按 `store_pipeline: "Cache|Posix"` 选择具体的组合构造函数。这里的两个名字作用不同，弄错其中一个会在不同阶段报错。[V1 工厂](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/factory_v1.py) · [组合 builder](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/pipeline/connector.py)

{{< trace >}}
title: "一次构造，两种查找"
actors: ["调用方", "V1 工厂", "管线类", "注册表"]
steps:
  - from: 0
    to: 1
    label: "请求 Store"
    detail: "配置的 ucm_connector_name 是 UcmPipelineStore。"
  - from: 1
    to: 2
    label: "导入并构造"
    detail: "loader 导入类，工厂交给它本次配置。"
  - from: 2
    to: 3
    label: "查组合名"
    detail: "管线用 store_pipeline 的完整字符串查询 builder。"
  - from: 3
    to: 2
    label: "返回 builder"
    detail: "查到组合后，调用对应的构造函数装配实际后端。"
  - from: 2
    to: 1
    label: "构造成功"
    detail: "此时依赖库和已请求的资源也需要满足初始化条件。"
  - from: 1
    to: 0
    label: "返回实例"
    detail: "调用方现在可以用 Store 接口查找和读写。"
{{< /trace >}}

| 现场 | 已经走到了哪一步 | 先核对什么 |
|---|---|---|
| 找不到指定的 Store | 查 Python 类 | `ucm_connector_name` 和实际工厂 |
| `unknown store pipeline` | 已进入管线构造，组合查找失败 | [注册表](https://github.com/ModelEngine-Group/unified-cache-management/blob/c871308c0fed022dc8f5e840705777e5fcf0482d/ucm/store/pipeline/connector.py#L413-L429)逐字匹配，例如 `Cache\|Ds3fs` 区分大小写 |
| 无法加载某个 .so | 可能在导入模块时，也可能在组装具体后端时 | 从异常栈确认是哪一个库及其运行时依赖 |

## 为什么导入发生在创建时

`register_connector` 登记一个捕获模块路径和类名的 loader。进程只创建所选 Store 时才执行对应模块的导入，因此没有选用某个后端的进程不会仅因读取注册表而载入其原生库。相同注册名重复登记会触发错误，未登记的名字到创建时才会报不支持。

两套工厂面向不同基类。配置 `UcmPipelineStore` 调到 V1 工厂，实际注册其路径为 `ucm.store.pipeline.connector`；旧接口工厂中保留不同 Store 的注册，例如 `UcmMooncakeStore`。查看可用名称应当先从调用方选中了哪套工厂入手。[旧接口工厂](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/factory.py) · [V1 工厂](https://github.com/ModelEngine-Group/unified-cache-management/blob/v0.9.1/ucm/store/factory_v1.py)

## 一个拼错组合名的例子

键 `ucm_connector_name` 正确而 `store_pipeline` 填成未注册的组合时，第一层仍可找到 `UcmPipelineStore`。若模块和依赖库导入成功，builder 找不到组合时会在装配具体后端之前抛出 `ValueError`。在上游源码目录可用下面两次检索区分这些阶段。上层只需选择一种已支持的组合，文件权限、原生库和后端资源仍由实际部署提供。

```bash
rg -n 'register_connector|create_connector' ucm/store/factory_v1.py
rg -n 'UcmPipelineStoreBuilder.register' ucm/store/pipeline/connector.py
```
