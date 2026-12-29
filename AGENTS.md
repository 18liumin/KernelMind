# KernelMind 开发与交接

继续开发请先看 [下一阶段开发手册](docs/NEXT.md)，按任务表核对已完成项。

先读 README.md 和 docs/README.md，设备工作另读 docs/NPU_HANDOFF.md 、docs/BRIDGE.md 与 docs/UPSTREAM.md。此仓库独立实现，不是 NVIDIA KDA 的源码分支。不能把 CPU 模拟和历史看板当作 NPU 证据。

- 开发安装使用 python -m pip install -e .，测试用 python -m unittest discover -s tests -v。执行 kernelmind check 复测基线。通过 kernelmind --help 查看入口。
- 任务定义在 tasks/，调度在 src/kernelmind/workflows/，验收在 src/kernelmind/judge/，设备模板在 runtimes/ascend/。修改源文件后重新编译，不修改 runs 中生成的副本。
- 仅执行可信参考与源文件。保持验收容差，不向模型泄露随机复核数据。默认使用离线规则，不自动调用在线模型。
- 真机验收在项目根运行 bash tools/npu_smoke.sh。单独建立设备策略注册表，设备与主机不可混用状态。将实际命令、失败、修复和测试结论写到 docs/NPU_RESULTS.md。
