# KernelMind v1.0

在本目录运行命令。先阅读 README.md、docs/NPU_HANDOFF.md、docs/DESIGN.md、docs/VALIDATION.md。当前只验证了 CPU。NPU 调试从 python3 doctor.py --backend ascend 和 bash npu_smoke.sh 开始，使用主机已分配设备。失败时查看首个失败阶段，修项目源文件，重新生成候选。保留精度标准、失败记录和 CPU 测试。不要将 demo 的 CPU 数字报告为真机成绩。验收后按手册写 docs/NPU_RESULTS.md。离线验收不需要模型凭据。

v0.3 另读 docs/TEAM.md。先用 --team rules --confirm，不自动调用在线模型。demo03 是 CPU 复测反例，不是设备数据。

V0.4 请阅读 docs/SKILLS.md，仅复用本机重新验证的卡片。

V1.0 先读 docs/META.md 和 docs/KDA.md。必须显式指定 --backend ascend 重建源，保留本机数据在工程外。用独立 registry，不直接部署未晋升策略。补交真机证据 docs/NPU_RESULTS.md。
