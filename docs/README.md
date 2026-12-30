# KernelMind 文档

|阶段|阅读顺序|
|---|---|
|第一次运行|[安装与快速开始](../README.md) → [任务契约与源码评测](TASKS.md)|
|优化已有算子|[调度与复测](TEAM.md) → [连续搜索与恢复](TEAM.md#用-kda-工作区连续搜索) → [自有负载与评测边界](KDA.md)|
|给源码提案提供知识|[离线检索与来源审计](KNOWLEDGE.md)|
|研究经验迁移|[跨任务技能](SKILLS.md) → [搜索策略对照和回滚](META.md)|
|接入昇腾|[上游迁移方案](UPSTREAM.md) → [KDA 执行接口](BRIDGE.md) → [真机调试](NPU_HANDOFF.md)|
|隔离评测与协作|[CPU 容器验收](SANDBOX.md) → [复测交接模板](../.github/ISSUE_TEMPLATE/device-validation.md)|
|接手下一阶段开发|[v1.5 任务、依赖与验收](NEXT.md)|
|开发和验收|[模块与实验格式](DESIGN.md) → [测试证据](VALIDATION.md)|

## 从早期脚本迁移

安装后统一使用 `kernelmind`，也可以使用 `python -m kernelmind`。旧参数保留，命令名映射如下。

|旧入口|新子命令|
|---|---|
|km.py / search.py|generate / run|
|doctor.py / check_examples.py|doctor / check|
|dashboard.py|dashboard|
|skills.py / meta.py|skills / meta|

基线移动到 `tasks/<name>/baseline.json`。历史结果收在 [archive/](archive/)，它们只用于阅读。源代码指纹已改变，不能从旧目录直接续跑。可用 `kernelmind run softmax --replay 路径/best.json` 重新评测同名任务的旧方案。所有新结果默认写入执行命令时所在目录的 runs/。
