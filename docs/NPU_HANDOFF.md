# 交给下一位 Agent 的 NPU 调试手册

## M2 实验交接

[真机验收通过](https://github.com/18liumin/KernelMind/pull/30#issuecomment-8209192100)，已合入 `d52ebb6`。910B4 / CANN 8.5.0 单种子 2042，主机同步计时。向量版对 Kahan 为 1.20–2.13×，对 plain 为 1.32–1.97×，四宽度共 40 对全胜。默认搜索不变。 复核时将回执中每个配对数组按顺序转为 `order, baseline_us, winner_us, ratio` 四字段对象，再运行 `tools/verify_confirmation.py`。下一步见 [Docker 验收 #2](https://github.com/18liumin/KernelMind/issues/2)。

## 验收目标

在已获授权的 Linux 昇腾主机上解压源码，进入 KernelMind 根目录。先读 README.md、本文、docs/DESIGN.md 和 docs/VALIDATION.md。目标是让同一份源码在目标机通过五算子精度回放和多核调度验证。保留 CPU 回归，不放宽容差，不改参考值，不用 CPU 输出伪装设备结果。先读 [910B4 首验](NPU_RESULTS.md)。新版本需复测基线与候选是否分别加载自身的动态库。

共享设备请先阅读[租约与真机交接](BRIDGE.md)，用 npu-run 包裹下文的冒烟脚本。

需要接手 KDA 工作区时，按[工作区步骤](BRIDGE.md#让-agent-从-kda-工作区开始)创建独立的 Add 实验，真机预检通过后再提交。

完成单次提交验收后，再按 [KDA 连续搜索](TEAM.md#用-kda-工作区连续搜索)执行小预算实验。核对 loop.json、各次 submission.json 和逻辑卡号。CPU 实验目录不可用于真机续跑。

## 1. 建立环境

使用主机已有的驱动和 CANN 环境。确认分配的逻辑卡号、芯片型号和 CANN 安装目录，不要重装驱动或重置他人任务。先在同一 shell 中执行管理员提供的 set_env.sh。下面的变量需按当地实际值设置。

```bash
uname -a
python3 --version
python3 -m pip install -e .
cmake --version
c++ --version
npu-smi info
# 若尚未初始化，source 实际的 set_env.sh
echo "$ASCEND_HOME_PATH"
# KM_SOC 取本机 CANN 示例中验证过的 SOC_VERSION，区分大小写
export KM_SOC="<实际的 SOC_VERSION>"
export KM_DEVICE=0  # 按已分配的逻辑卡号修改
kernelmind doctor --backend ascend
```

需要 Python 3.8+、NumPy、C++17、CMake 3.16+、CANN 编译开发组件、ACL 头文件和运行库。缺 Python 依赖可在独立环境执行 python3 -m pip install -e .。doctor 只检查路径和变量，ready 并不保证驱动、编译器或设备可用。记录工具版本、驱动版本、SoC、逻辑设备、环境初始化方式和代码包校验值。无需 Codex 登录。

## 2. 执行验收

```bash
python3 -m unittest discover -s tests -v
bash tools/npu_smoke.sh
```

CANN 8.5.0 的 aarch64-linux 目录已加入自动搜索。首次复测先取消 KM_ASCENDC_CMAKE 覆盖，查看 doctor 的 ascendc 字段。若自动发现失败，再按首验记录显式指定。

脚本开启 pipefail，失败即停止。首先输出 runs/npu-smoke-随机串。doctor.json、add.log、examples.log、search.log、replay.log 在该目录。新增 timing.json 由 tools/npu_evidence.py 生成，使用 ldd 核对通过评测的搜索及回放程序是否解析到各自的 build/lib/libkm_kernel.so，保存库摘要和七批 samples_us。仅对本项目可信构建运行 ldd。检查脚本退出成功后再读取文件。这里记录的是宿主同步耗时，单位为微秒。五算子汇总单独存放在 examples.log 末行给出的目录。失败先定位首个出错阶段。脚本要求基线和至少一个多核方案通过，并换 seed 回放最优调度。不要求 plain 求和方案通过。

分步重现时，在项目根目录执行以下命令。

```bash
kernelmind generate add --backend ascend --replay tasks/add/baseline.json
kernelmind check --backend ascend
kernelmind run reducesum --backend ascend --jobs 1 --budget 4 --repeats 10
# D 使用上条命令首行目录
kernelmind run reducesum --backend ascend --replay "$D/best.json" --seed 123
```

建议再跑 softmax、rmsnorm 的多核搜索。用 --jobs 1 隔离编译问题。确认结果稳定后再加大预算。每次切换设备或编译环境新建实验，禁止直接使用 Mac 上的二进制、CMake 缓存或 CPU 排名。

## 3. 从首个失败排查

|现象|排查和修改位置|
|---|---|
|找不到 ascendc.cmake|在 ASCEND_HOME_PATH 下查找真实文件，export KM_ASCENDC_CMAKE 为绝对路径。核对 CMakeLists.txt 的 ascendc_library 和 SOC_VERSION 是否匹配本机示例。|
|CMake 或编译失败|先看数字目录的 build.log。进入该目录运行 cmake --build build --verbose。配置未成功时先执行 cmake -S . -B build。对照同版本官方最小工程确认内核编译入口、头文件、宏和主机封装。|
|编译通过但找不到库|对 build/run_kernel 使用 ldd，核对环境脚本、libascendcl.so 和生成的 km_kernel 库，检查 CMake 链接及运行路径。|
|ACL 报错或超时|记录 runner.cpp 首个失败调用和错误码。检查逻辑卡映射、驱动与运行库兼容性、设备占用、进程日志。先跑同机官方 Add 示例隔离环境。|
|stdout 字节数异常|run_kernel 只允许二进制输出。将调试日志重定向到 stderr。检查是否有运行库往 stdout 写日志。|
|Add 精度错|先看 codegen.py 中 TBuf、DataCopy、地址偏移、对齐和同步。CPU 的 PipeBarrier 是空操作。按目标 CANN 版本检查跨流水依赖，必要时改为队列或显式事件。|
|仅归约错|检查向量写到 GetValue 标量读、标量到 Duplicate、回写之间的同步及编译器重排。先对照补偿求和。plain 在对消输入上失败是已知情况。|
|仅多核错|核对 GetBlockIdx、启动块数、核类型和每一行写入范围。重点看 1、3、7、5 行的第二组数据。|
|耗时噪声大|查看七批原始 samples，避开共享负载，独立复测。当前是主机同步墙钟时间，正式优化需另用目标平台事件或 profiler 对照。|

改动应落在项目源码而非 runs 下的生成副本。每次修复重新生成并编译，保留失败目录。若目标工具链不支持当前模板，先以官方单核 Add 工程完成等价替换，再逐条恢复指令。

## 4. 交付与后续边界

完成后新增 docs/NPU_RESULTS.md。按环境、运行命令、首个错误、根因、改动文件、CPU 回归、五算子逐宽度误差、多核证据、七批计时、未解决项记录。附带对应的 JSON、源码和构建日志，去掉凭据、无关环境和设备标识。报告中区分 CPU、NPU、官方评测三个结果来源。

目前没有 CANNBench wheel、任务包适配或官方分数。接榜前以当时的官方任务包为准，核实 launch ABI、输入输出、类型、形状、工作空间、流、容差及打包命令。ReduceSum 内部广播需改成要求的实际输出。不得把主机端 execute() 的切片当成正式设备算子接口。不要直接提交未验证的候选。

## 5. 团队复测

原始 smoke 通过后执行以下离线流程，保留 state.json、best.json、index.html 及数字目录。参见 [决策与复测](TEAM.md)。

```bash
kernelmind run reducesum --backend ascend --team rules --budget 8 --jobs 2 --confirm
```

首轮最快与复测成功分别报告。若有可追溯的本机基线计数器，可新建一次同参数实验并加 --profile 实测文件路径。记录指标口径和来源。不使用文档样例数字。若确认失败，报告各宽度表现，不放宽阈值。

## 6. 跨算子验证

按 [跨算子手册](SKILLS.md) 重建本机搜索并验证规则，输出源与目标的 JSON。CPU 的 demo04 仅作格式参考，验证失败时不得手工改为 validated。

## 7. 设备对照

先通过前面基础验收，再执行如下操作。D 指第一条命令的实验目录。无需模型连接。

```bash
kernelmind run reducesum --backend ascend --team rules --budget 6
kernelmind meta runs/npu-registry --train "$D/state.json" --holdout silu softmax --budget 3
kernelmind run rmsnorm --backend ascend --policy runs/npu-registry/active.json --budget 6 --jobs 1 --confirm
```

验收范围见 [KDA 适配](KDA.md) 和 [策略切换](META.md)。优先确认计时后第二次 H2D、stream 同步和两份输出。若私有阶段失败，增加公开压力测试定位，不对优化方泄露随机样本。记录每组设备型号、使用的采集数据清单摘要、各宽度对照中位数和胜场。只有通过判定才允许写入活动版本。正式部署前仍需独立的只读评测进程、空闲设备计时、模型端到端验证和官方任务适配。
