# 下一阶段开发手册 · v1.5

M4 离线接口已合入 `5276ac9`。[离线联测](https://github.com/18liumin/KernelMind/pull/34#issuecomment-8211811067)已通过，使用合成快照与模拟模型。上游官方身份未证实，未导入第三方正文。

M5 [首次真实配对](PROPOSAL_AB.md)已完成源码审查，等待隔离验证。保留大数平方溢出探针，勿将单次提案差异归因为知识收益。

M6 [官方 RMSNorm 同缓冲双输出](https://github.com/18liumin/KernelMind/issues/48#issuecomment-8217953699) 12/12 通过。[计时工具 #51](https://github.com/18liumin/KernelMind/pull/51) 已合并。设备 Agent 负责[四宽度绝对耗时 #52](https://github.com/18liumin/KernelMind/issues/52)，主线复核原始样本和双输出精度。尚无实测耗时或加速比。

接手基线为 `refactor/kda-npu` 分支的 `5dabab5`（已合并 910B4 首验修复和源码提案）。任务进度见下表。接手时先检查最新提交和工作区，再更新下表。已有真机且目标是调试当前版本的 Agent 可直接按 [NPU 手册](NPU_HANDOFF.md) 开工，无需等待 v1.5。

## 先复现现状

目前 `loop` 只能选调度编号，源码由模板生成。`submit` 能编译已审阅的完整源码，权限与宿主账户相同。KDA 集成覆盖任务加载、工作区和执行接口。上游 launcher、容器隔离、真实 NPU 性能均未验收。

在仓库根目录新建虚拟环境并按 [README](../README.md) 安装。先确认 CPU 路径，再按 [KDA 工作区准备](BRIDGE.md#让-agent-从-kda-工作区开始) 配置 Python 3.13、固定提交和补丁。完整环境的历史基线为 38 项测试，记录本次通过、失败和跳过数。没有 KDA 时可先跑离线提案回归。

```bash
git status -sb
git log -1 --oneline
python -m kernelmind doctor
python -m kernelmind check
python -m unittest discover -s tests -v
```

验收 KDA 的并行提案与恢复时，使用 [连续搜索示例](TEAM.md#用-kda-工作区连续搜索)。已用过的实验目录不要覆盖。代码变更会改变指纹，更新后从新目录回归。

## 开发顺序

|任务|前置条件|完成标志|状态|
|---|---|---|---|
|A 源码提案|本地 Python|离线生成候选文件和可复核的来源记录|[已实现，在线模型待验](TASKS.md#生成待审阅源码)|
|B 隔离编译与执行|可用的隔离运行环境|可信判分端验证结果，隔离不可用时拒绝自动执行|[CPU 原型已实现，设备端无 Docker，待独立环境验收](SANDBOX.md)|
|C 错误修复与续跑|A、B|错误候选经一次修复通过，失败与中断均可重放|待开发|
|D 真机分析|当前版本真机冒烟通过|核对设备计时和性能报告，记录原始证据|[首验完成](NPU_RESULTS.md)，[ReduceSum 交错复测通过，设备计时仅单次采样](https://github.com/18liumin/KernelMind/issues/3)|
|E 经验复用|C 有可信实验记录|在未参与提取的任务上完成等预算对照|单种子等预算对照完成，待多种子复验|

### A · 源码提案

当前入口为 [propose](../src/kernelmind/workflows/propose.py)，回归用例在 [test_propose.py](../tests/test_propose.py)。下一项为 B。五个算子配对复算已完成，[KDA 精简执行协议验收通过](https://github.com/18liumin/KernelMind/issues/7)，[完整工作区同解释器分进程验收通过](https://github.com/18liumin/KernelMind/issues/8)，[真机调度循环与续跑已通过](https://github.com/18liumin/KernelMind/issues/9)，[迁移试验完成](https://github.com/18liumin/KernelMind/issues/10)，[单种子等预算对照完成](https://github.com/18liumin/KernelMind/issues/11)，下一项为[多种子复验](https://github.com/18liumin/KernelMind/issues/12)。

从 [调度循环](../src/kernelmind/workflows/loop.py) 的 choose 和 evaluate 入手，保持调度模式默认行为。建议新增独立的源码提案接口，先用离线样例实现，再接模型。第一批测试只写文件，不加载、编译或运行模型输出。

- 输入为公开契约、[Add 示例](../examples/source-add/kernel.cpp)、允许修改的入口和上一轮公开诊断。沿用 [源码接口](TASKS.md)，保持 km_op、km_launch 和数据布局。
- 每个候选保存 kernel.cpp 和元数据。记录任务、父候选摘要、源码 SHA-256、生成方式和尝试编号。控制端决定写入路径，拒绝空输出、多文件、符号链接和目录越界。重复源码不重复判分。
- 用固定样例覆盖成功、格式错误、重复、路径异常和中断重试。给编译入口加测试替身，断言提案阶段不会启动编译器。保持原有 [循环测试](../tests/test_loop.py) 通过。

### B · 先隔离，再自动执行

从 [CPU 容器验收](SANDBOX.md) 开始。手动入口为 kernelmind sandbox，目前只做正确性预检。真实容器和设备隔离验收之前不要接到自动修复循环。

核对 [执行器](../src/kernelmind/bridge/kda.py)、[构建](../src/kernelmind/backends/build.py) 和 [判分](../src/kernelmind/judge/evaluator.py)。现有工作目录、进程组和设备租约只管理资源。自动源码模式需要把编译和运行都放入受限环境，先验收 CPU 路径，再单独验收设备映射。

- 仅提供必要工具链、只读候选、临时输出目录和指定设备。禁用网络，限制时间、内存、进程数和日志容量。宿主凭据、参考实现、隐藏种子和成绩账本留在可信端。
- 由可信端构造输入、核验输出并记录计时来源。候选打印的通过标志和自报时间不能作为排名依据。隐藏阶段只返回通过或失败。
- 用无敏感内容的测试文件验证越界读写被拒绝。验证超时回收、设备锁释放、伪造结果被拒绝。隔离缺失时停止自动执行，保留 A 的提案产物。

### C · 加入修复循环

复用 [提交评测](../src/kernelmind/workflows/submit.py) 和 [KDA 提交适配](../src/kernelmind/bridge/submission.py)。区分候选错误、基线失败和设备故障。仅将截断并清理后的编译错误或公开精度诊断发给新会话。每次修复计入预算，持久化父子关系和待执行项。基础设施故障保留待执行项，恢复时核对源码、任务、设备和环境指纹。

验收样例依次覆盖编译失败后修复、Add 错写为 Sub、隐藏失败不泄露细节、重复修复耗尽预算、评测中断后续跑。四种宽度必须沿用现有复测标准。精度通过且未确认加速时允许没有胜出候选。

### D · 可并行推进的真机工作

按 [真机手册](NPU_HANDOFF.md) 先复现官方 Add、项目基线和 KDA 单次提交。记录芯片、设备号、驱动、CANN、编译器和命令。以同卡交错复测为基础，对照设备事件与主机同步计时，先保留原始 msprof 报告，再根据实际列名、单位和工具版本开发解析器。缺失指标不得填零。用脱敏样本测试解析，交给 [已有指标校验](../src/kernelmind/agents/advisors.py)。将实测结果写到 docs/NPU_RESULTS.md，区分模拟、真机和未验证项目。

### E · 用对照实验验证经验

沿用 [技能迁移](SKILLS.md) 和 [策略回滚](META.md)。分离经验来源任务与验收任务，同一硬件、预算和输入下比较启用与禁用经验两组。记录正确率、首次通过所需次数、复测加速比和失败成本。禁止将 CPU 计时用于选择 NPU 策略。

[910B4 多种子复验](NPU_RESULTS.md) 已完成。技能组仅在一个种子上提前达标，保持手动启用。[离线复核工具](VALIDATION.md) 已合入。提交性能证据时运行 `python tools/verify_confirmation.py FILE`，核对 verdict 和 accepted，另附精度记录，并在构建机按[动态库核验步骤](VALIDATION.md#离线核对动态库归属)生成脱敏摘要。

## 每次交接

更新任务表和 [验证记录](VALIDATION.md)，附提交号、运行环境、可复现命令、通过与跳过项、失败阶段和下一条可执行操作。不要提交原始请求、隐藏输入、凭据或整份 runs 目录。只有完成 A、B、C 的实际验收，才能声明自动源码修复链路可用。NPU 结论另附真机记录。

### RMSNorm 换输入检查

对重新构建的可信 runner 可选调用 `kernelmind.judge.verify.swap3(exe, "rmsnorm", seed=0, results=[])`。保留传入的列表以读取逐轮结果。默认计时仍使用 A→B。[真机验收与限制](NPU_RESULTS.md#rmsnorm-同缓冲区三轮回归)。

### RMSNorm 混合尺度检查

用 `kernelmind.judge.verify.check_ood(exe, "rmsnorm", seed=0, results=rows)` 收集八行误差，调用前设 `rows = []`。此项仍需显式调用，默认计时未变。[验收记录](NPU_RESULTS.md#rmsnorm-混合尺度回归)。

### RMSNorm 严格模式

从 46fb549 起，`kernelmind run rmsnorm --strict --budget 1 --jobs 1` 会在计时前依次执行上述两项检查。续跑时重复传入 `--strict`，切换模式需新建实验。旧状态缺少该字段时按普通模式处理。仅使用支持三轮协议的 runner。

主线在 macOS 上验证了从预算 1 续跑至 2，每个候选均留下 3 轮换输入和 8 行混合尺度记录。省略严格选项的续跑以状态码 2 退出，状态文件逐字节不变。全套 123 项中通过 116 项，跳过 7 项。[910B4 联合流程](NPU_RESULTS.md#rmsnorm-严格模式续跑) 已验收。[主机与设备计时对照](NPU_RESULTS.md#rmsnorm-主机与设备计时对照)已完成。用 `python tools/parse_op_summary.py SUMMARY.csv --repeats 10` 离线复核 #24 的单流报告。下一步核实带宽与计算利用率的来源和单位，缺少硬件指标时不要从任务耗时推算百分比。

### 910B4 性能分析

[现有字段核对](NPU_RESULTS.md#910b4-利用率字段核对)已完成。先从 #24 留存报告剔除预热和换输入，比较两组稳态管道时间，再决定是否优先优化逐元素归约。未确认指标定义前保持调度策略不变。

[真机验收通过](https://github.com/18liumin/KernelMind/pull/30#issuecomment-8209192100)，已合入 `d52ebb6`。910B4 / CANN 8.5.0 单种子 2042，主机同步计时。向量版对 Kahan 为 1.20–2.13×，对 plain 为 1.32–1.97×，四宽度共 40 对全胜。默认搜索不变。 复核时将回执中每个配对数组按顺序转为 `order, baseline_us, winner_us, ratio` 四字段对象，再运行 `tools/verify_confirmation.py`。下一步见 [Docker 验收 #2](https://github.com/18liumin/KernelMind/issues/2)。
