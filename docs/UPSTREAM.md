# 从 NVIDIA KDA 演进到昇腾

## 技术选择

以 [NVlabs/KDA 的公开提交 0fdb470](https://github.com/NVlabs/kda/tree/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce) 为比较基准。保留独立的 KernelMind 设备运行和验收接口。[可选适配器](BRIDGE.md) 已用上游 ExecRequest 调用 Add 的本地评测。常规安装不依赖 KDA。

[上游自定义示例](https://github.com/NVlabs/kda/tree/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/examples/custom_task_example/score_topk_selector) 使用 task.toml 关联工作区和 eval.py。下面命令只解析元数据，不导入上游脚本。

```bash
kernelmind inspect-kda /path/to/kda/examples/custom_task_example/score_topk_selector
```

示例是 BF16 TopK 选择任务，当前 FP32 固定宽度执行器不能直接承载。KernelMind 中的 [task.toml](../tasks/add/task.toml) 使用自定义 kernelmind 表；同名文件不代表协议兼容。

## 哪些保留，哪些替换

|上游职责|昇腾路径|状态|
|---|---|---|
|任务包与代表性输入|独立参考、基线、输入摘要和容差|本地 FP32 任务可导出到 KDA，尚不支持反向转换|
|工作流与 agent skills|沿用计划、提交、复测分离原则，替换硬件知识|已有本地工作流，上游 launcher 尚未接入|
|gpu-run 和设备锁|实现 NPU 卡租约、进程超时与清理、并行隔离|同机协作锁和超时清理已在 CPU 验证，未隔离物理设备|
|CUDA 构建和运行|CANN、Ascend C、ACL 和 CMake|[910B4 首验通过](NPU_RESULTS.md)，动态库隔离待复测|
|计时与 profiler|设备事件、msprof、同卡交错复测|当前只做主机同步计时及手动指标导入|
|独立 judge|只读任务、独立账户或容器、私有数据和评分账本|逻辑已分层，无安全沙箱|

## 第一个可验收的迁移里程碑

1. 在目标卡上跑同版本官方 Add，再执行 [NPU 手册](NPU_HANDOFF.md) 和 kernelmind submit add examples/source-add/kernel.cpp --backend ascend --confirm。保留编译、设备和计时记录。
2. 把相同的 Add 任务交给 KDA 外部工作流，只让 agent 修改候选源码。设备服务返回诊断和分数。错误实现必须被拒绝，超时必须释放卡。导出候选和基线的实际设备用时。
3. 用 RMSNorm 验证归约、数据搬运、非整除分核及真实模型输入。在相同任务、相同硬件和预算下比较上游编排和本地搜索。通过后再适配 CANNBench，不把模拟时延计作成绩。

上游 [包配置](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/pyproject.toml) 依赖 NVIDIA 管理库，并对运行环境有不同 Python 要求。优先让设备 worker 与上游编排分环境部署。实际复制或分发上游文件时按 [Apache-2.0](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/LICENSE) 保留适用许可、声明及修改记录。

## 上游代码审查清单

以本文固定提交为准，升级时复核以下三个接口。当前对接执行协议和任务加载器，租约由本地管理。语言注册补丁位于 [tools/ascendc.patch](../tools/ascendc.patch)。

1. [GpuExecutor 协议](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/src/kda/backends/executor.py) 负责异步执行。适配器应保持 capacity、runtime_identity、execute、aclose 的语义，设备服务管理卡号、工作目录、超时和日志。缓存键纳入 SoC、CANN 版本、设备运行时与编译参数。
2. [设备租约](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/src/kda/judge/gpu_lease.py) 读取 CUDA_VISIBLE_DEVICES 并使用 NVML。昇腾实现要按本机可见设备和授权卡分配，支持进程退出后回收。用两次同卡并发请求验证串行化，再验证异常回收。
3. [语言注册表](https://github.com/NVlabs/kda/blob/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce/src/kda/tasks/languages.py) 定义语言所用运行环境。增加 Ascend C 需要明确源码入口、工具链镜像、编译命令和 ABI，同时核对任务加载器与后端类型校验。在任务包完成等价验收前，不能直接将 CUDA 成绩与昇腾结果混排。
