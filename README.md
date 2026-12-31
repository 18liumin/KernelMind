# KernelMind

面向昇腾 Ascend C 的算子研发实验框架。给定参考实现和输入约束，可以生成基线、评测自己的内核、搜索调度方案，并检查加速是否能在不同输入宽度上复现。

项目参考 [NVlabs/KDA](https://github.com/NVlabs/kda) 的任务组织和评测设计，由 KernelMind 独立实现。

## NPU 开发路线图

[实时里程碑](https://github.com/18liumin/KernelMind/milestones) · [开发分支](https://github.com/18liumin/KernelMind/tree/refactor/kda-npu) · [真机数据](https://github.com/18liumin/KernelMind/blob/refactor/kda-npu/docs/NPU_RESULTS.md) · [接手手册](https://github.com/18liumin/KernelMind/blob/refactor/kda-npu/docs/NEXT.md)

| 阶段 | 目标与验收条件 |
|---|---|
| [M1 · 评测与性能分析](https://github.com/18liumin/KernelMind/milestone/1) | 910B4 已完成五个 FP32 算子的精度验证。RMSNorm 支持计时前换输入、混合尺度检查和严格续跑，msprof 报告可离线复核。 |
| [M2 · 向量归约](https://github.com/18liumin/KernelMind/milestone/2) | [真机验收通过](https://github.com/18liumin/KernelMind/pull/30#issuecomment-8209192100)，已合入 `d52ebb6`。910B4 / CANN 8.5.0 单种子 2042，主机同步计时。向量版对 Kahan 为 1.20–2.13×，对 plain 为 1.32–1.97×，四宽度共 40 对全胜。默认搜索不变。 |
| [M3 · 隔离执行与源码修复](https://github.com/18liumin/KernelMind/milestone/3) | 先在 Linux Docker 验证隔离与清理，再测试编译失败修复、预算耗尽、隐藏测试脱敏和中断恢复。 |
| [M4 · 昇腾知识检索](https://github.com/18liumin/KernelMind/milestone/4) | [知识卡手册](docs/KNOWLEDGE.md) · [离线联测](https://github.com/18liumin/KernelMind/pull/34#issuecomment-8211811067)已通过，使用合成快照与模拟模型。上游官方身份未证实，未导入第三方正文。 |
| [M5 · 源码提案与知识对照](https://github.com/18liumin/KernelMind/milestone/5) | [首次真实配对](docs/PROPOSAL_AB.md)审计通过。两侧均采用标量归约，尚未验证精度或性能。 |
| [M6 · 官方算子基线](https://github.com/18liumin/KernelMind/milestone/6) | [验收标准](docs/BENCHMARK.md) · [官方 RMSNorm 同缓冲双输出](https://github.com/18liumin/KernelMind/issues/48#issuecomment-8217953699) 12/12 通过。[计时工具 #51](https://github.com/18liumin/KernelMind/pull/51) 已合并。设备 Agent 负责[四宽度绝对耗时 #52](https://github.com/18liumin/KernelMind/issues/52)，主线复核原始样本和双输出精度。尚无实测耗时或加速比。 |
| 后续方向 | 用独立算子和真实负载检验经验迁移，记录失败样本、达标所需次数和端到端收益。 |

性能数据以各实验注明的项目基线为准。CPU 模拟只用于功能回归。最新进展见各里程碑关联的 Issue 和 PR。

## 五分钟跑通

在仓库根目录操作。需要 Python 3.8+（建议 3.11）和 C++17 编译器。以下流程不使用模型账号。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
kernelmind doctor
kernelmind tasks list
kernelmind run softmax --budget 4 --confirm
```

首行是实验目录。打开最后打印的 `index.html` 查看候选、失败阶段和复测结果。检查 `state.json` 中的 `confirmation.accepted` 判断是否确认加速。命令成功只表示存在合格方案。

## 选择工作流

|我要做什么|从哪里开始|
|---|---|
|查看任务和误差标准|`kernelmind tasks show rmsnorm`|
|检查五个基线|`kernelmind check`|
|在 CPU 容器中预检提案|[隔离评测与验收](docs/SANDBOX.md)|
|生成待审阅的完整源码|[propose 使用手册](docs/TASKS.md#生成待审阅源码)|
|提交可信 C++ 源文件|`kernelmind submit add examples/source-add/kernel.cpp --confirm`|
|用 Codex 生成计算计划|`kernelmind generate softmax --agent codex`，需要已登录的 Codex CLI|
|扩展自己的任务|[自定义任务和源码接口](docs/TASKS.md)|
|并行提案、断点续跑|[KDA 连续搜索](docs/TEAM.md#用-kda-工作区连续搜索)|
|创建 KDA 算子工作区|[安装 Ascend C 补丁并生成工作区](docs/BRIDGE.md#让-agent-从-kda-工作区开始)|
|用 KDA 执行提交|[设备租约和执行接口](docs/BRIDGE.md)|
|接手 NPU 调试|[设备验收手册](docs/NPU_HANDOFF.md)|
|评估 NVIDIA 上游迁移成本|[KDA 与昇腾的边界](docs/UPSTREAM.md)|

支持 Add、SiLU、ReduceSum、Softmax、无权重 RMSNorm。当前接口接受连续二维 FP32，1–1024 行，宽度为 64、128、256、512。自动搜索调整已有计划的调度。完整 C++ 实现可单独提交评测，尚未自动进化任意源码。

**信任边界**　参考实现与提交源码会以本机权限运行。只在可信环境执行已审查的文件。当前未提供容器级隔离。

## 目录与文档

|目录|职责|
|---|---|
|[tasks/](tasks/)|每个算子的契约、基线和独立参考|
|[src/kernelmind/](src/kernelmind/)|统一 CLI、工作流、评测、硬件适配和策略|
|[runtimes/ascend/](runtimes/ascend/)|Ascend C 构建、ACL 运行器、CPU 模拟头文件|
|[examples/](examples/)|外部任务和单文件内核|
|[tests/](tests/)|单元、集成和错误实现回归测试|
|[tools/](tools/)|NPU 冒烟测试|

[下一阶段开发手册](docs/NEXT.md) · [文档导航](docs/README.md) · [实验协议](docs/DESIGN.md) · [验证记录](docs/VALIDATION.md) · [Agent 接手说明](AGENTS.md)
