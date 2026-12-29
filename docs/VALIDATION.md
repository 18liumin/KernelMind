# 验证记录

## Python 3.11 工作区兼容性

固定 KDA 0fdb470 加载 Ascend C 和 Python 3.11 两个补丁后，在独立目录运行六项 KDA 集成测试均通过。另行执行 stage-kda add 及 --cell 提交，独立 Python 3.11 CPU worker 基线与候选均通过。设备验收见 [#8](https://github.com/18liumin/KernelMind/issues/8)。

## CPU 隔离预检原型

macOS、Python 3.13、完整 KDA 与 Ascend C 补丁下共 53 项，52 项通过，未配置 Docker 镜像的 test_real_docker 跳过。验证了输出上限、超时、缺少 Docker 时拒绝执行、提案摘要、模拟容器清理和伪造结果拒绝。真实 Docker 和 NPU 隔离仍未验收。复测见 [CPU 容器手册](SANDBOX.md)。

## 910B4 修复集成

合并 5c2475a 和 2d5fc84 后，在 macOS、Python 3.13、完整 KDA 与 Ascend C 补丁下通过 47 项测试和五个 CPU 基线。四项新增用例覆盖构建参数与库路径、CANN 目录发现、RMSNorm 转换和错误库拒绝。使用模拟 CANN 目录通过 CMake 配置，ldd 使用测试替身。设备首验见 [NPU_RESULTS.md](NPU_RESULTS.md)，本次修改仍需在 Linux 昇腾主机复测。

## 源码提案

基于 1e86301 的独立开发分支，Python 3.13 配合完整 KDA 与 Ascend C 补丁通过 43 项测试。五个 CPU 基线通过。新增测试覆盖单文件格式、离线回放与去重、模拟模型响应、链接与摘要检查、写入中断恢复。未调用在线模型，未执行生成的提案。后续已合并 [910B4 首验记录](NPU_RESULTS.md)。

## 连续搜索

Python 3.13、完整 KDA 与 Ascend C 补丁下通过 38 项测试。离线 Add 在 CPU 模拟下先评测两个候选，随后从磁盘恢复至累计三个。另用模拟评测器验证中断重试、拒绝跨后端续跑、失败后继续搜索和四宽度判定。没有调用在线模型，未验证 NPU 性能。

## 工作区与执行接口

Python 3.13 加载固定版本 KDA 与 Ascend C 补丁后，34 项测试全部通过。五种任务的契约转换均已验证。Add 在上游工作区中通过 CPU 评测，未确认加速。改成 Sub 被拒绝，修改公开契约被拒绝，改写工作区外层的 eval.py 不影响控制端重新生成的入口。未加载 KDA 时跳过 6 项测试，仅加载执行协议时跳过 2 项工作区测试。Python 3.11 在仓库外安装 1.3.0 wheel 后，五个 CPU 基线全部通过。

此前 Python 3.11 使用精简协议通过 32 项测试。覆盖范围包括单独加载 Square、读取 KDA 元数据而不执行上游脚本、将 Add 错写为 Sub 的源码拒绝测试。Python 3.11 安装 wheel 后在仓库外完成五算子基线回放和双逻辑核 Add 源码复测。正确性通过，未确认稳定加速。未做昇腾实机验收。

Python 3.13 加载完整上游源码，单独复跑的 4 项接口测试通过。通过 [KDA 执行接口](BRIDGE.md) 调用 Python 3.11 worker，Add 精度通过，未确认加速。将 Add 改为 Sub 后，基线通过，候选在 (8, 64) 的首元素被拒绝，退出码 1。另在仓库外通过安装包的 npu-run --cpu 调用 kernelmind check，五个基线全部通过。

## 历史 CPU 原型

2026-12-28，macOS x86_64，Python 3.8.10，NumPy 1.21.2，/usr/bin/c++。本次使用已有的模型计划和确定性调度搜索，没有再请求在线模型。

|检查|本机结果|
|---|---|
|python3 -m unittest discover -s tests -v|7 项通过。含非法指令、非法调度、模拟错误反馈、错误方案淘汰、种群去重、父代合法性、续跑和回放。|
|kernelmind check|五个算子共 20 组宽度均通过，详见[误差报告](archive/demo/reference/summary.md)。|
|kernelmind run reducesum --budget 6，随后续跑到 10|8 个合格，5 号和 10 号为 plain，对消输入预期 0，实测 -0.00037384033203125，被精度门槛拒绝。|
|--memory 上述 state.json --budget 3|先重测单核基线，再复测历史最优，随后完成一次交叉。历史冠军复测没有继续领先。|
|--replay 上述 best.json|重新生成、编译、双组精度验证和计时通过。|
|Chrome 离线渲染|核对候选行、父代链接、条形图及失败标记。|
|bash -n npu_smoke.sh 和本地运行|语法通过。Mac 预检未满足 Linux、CANN、SoC 等条件，按预期返回 1，未进入设备编译。|

[看板](archive/demo/index.html)和[原始记录](archive/demo/state.json)来自同一轮实验。调度编号 2 的单次实验中位数为 18.902 微秒，基线为 20.642 微秒，历史方案在另一次实验中为 23.092 微秒。样本不支持稳定加速结论。虚拟核按序执行，数据不代表昇腾性能。

demo 为只读示例，不对其续跑。包内不含编译产物、凭据或历史工作目录。NPU 接手时按[交接手册](NPU_HANDOFF.md)重新构建。

## 2026-12-29 · v0.3

本地 11 项单元和集成测试通过。新增对双角色模拟应答、硬件输入边界、交替顺序、噪声门槛及无合格父代的测试。ReduceSum 规则模式搜索 8 项，通过 6 项。顾问提名 #3、#5、#7。基线 #1 首轮 19.371 μs，候选 #2 首轮 18.896 μs。四宽度复测中位比值依次为 1.078、1.023、1.006、0.963，胜场为 4、5、3、1。未确认跨宽度优势。见 [看板](archive/demo03/index.html) 与 [配对结果](archive/demo03/state.json)。Chrome 已检查页面。未进行在线双模型会话或 NPU 实测。

## 2026-12-29 · v0.4

[本地迁移记录](archive/demo04/index.json)包含 ReduceSum 到 RMSNorm 的两条拒绝案例。普通累加在 RMSNorm 也满足容差，故补偿求和的精度优势未复现。4 块改 1 块未满足全部宽度的速度条件。保留原始试验，不以拒绝视为优化成功。技能接受、作用域和拦截路径另有单元测试。

## 2026-12-29 · v1.0

见 [同预算对照](archive/demo10/README.md)。21 项测试覆盖重复输出、固定系数近似、私有诊断、输入边界、训练留出隔离、版本晋升与回滚。CPU 实测使用合成 NPZ 和生成输入，没有真机或线上请求。

## 2026-12-29 · v1.1 · 离线复核 confirmation 配对计时

`tools/verify_confirmation.py` 离线复核本地 confirmation 文件：校验四宽度、每宽度 5 对交替顺序、候选编号与正有限耗时，重算 ratio、中位数、wins 与 accepted，拒绝缺失或矛盾字段。输出仅包含宽度、候选编号、统计值与判定，不透传路径、地址或环境变量。用法：`python tools/verify_confirmation.py FILE [FILE ...]`，全部复核一致返回 0，否则返回 1。测试 `tests/test_verify_confirmation.py` 以合成数据覆盖正常、正常落败、缺对、缺字段、错误顺序、错误候选、非有限值、伪造统计与脱敏共 14 项。910B4 上 6 份 #12 复验文件全部复核一致，未上传原始文件。

## 2026-12-29 · v1.2 · 离线校验动态库归属记录

`tools/verify_ldd.py` 离线读取已捕获的 ldd 文本与预期候选库相对路径，核对 libkm_kernel.so 解析后的真实路径；缺失、not found、重复、串用其他候选或符号链接转发时拒绝。只输出候选编号、库名与判定，错误以固定文案表示，不回显路径、加载地址或环境变量；不执行待测二进制、不调用 shell、不改线上评测。用法：`python tools/verify_ldd.py RECORD.json [RECORD.json ...]`，记录 schema 现为 {candidate, run_root, ldd_text}（首版 expected 字段已废弃，现行用法与匹配规则见 v1.4 节）。ok 仅证明记录与路径一致，不证明实际运行时加载。测试 `tests/test_verify_ldd.py` 共 15 项，覆盖正常、默认库名、缺失、not found、重复行、交叉候选、符号链接转发、无符号链接正例、缺字段、坏类型、非对象记录、批处理与脱敏输出及读错误脱敏。

## 2026-12-30 · v1.3 · verify_ldd 审查修复：候选绑定与脱敏加固

按主线 PR #16 审查意见修复 `tools/verify_ldd.py`（v2）：记录 schema 改为 `candidate`、`run_root`、`ldd_text`，由调用方提供可信 per-run 根目录，工具按 `<run_root>/<candidate>/build/lib/libkm_kernel.so` 重建预期路径并严格解析、比较真实文件；拒绝裸库名、`..` 越级、跨候选与跨运行同后缀路径，文件不可访问时不标为已核实。可信根经 realpath 规范化，允许根本身为别名；根以下任何组件（候选目录、build、lib、库文件）被符号链接转发即拒绝。`candidate` 仅在为正整数时输出、否则为 null；库名固定为 libkm_kernel.so，自定义库名拒绝；空记录数组按 invalid 处理且整体退出 1；stdout 与 stderr 均不回显路径、标记、加载地址或环境变量。测试 `tests/test_verify_ldd.py` 重写为 25 项，新增标记泄漏回归（stdout+stderr 双查）、空数组失败、自定义库名拒绝、跨运行同后缀、候选绑定缺失文件、目录冒充文件、临时目录模拟根别名的跨平台正例、候选目录与库文件符号链接重定向以及 `..` 越级；全套 104 项通过、7 项跳过。#11 留存 4 条真实 ldd 记录按新 schema（run_root + 候选绑定）回放均 ok，跨运行负例 invalid、退出码 1。ok 仅证明记录与路径一致，不证明实际运行时加载。
