# 首次真机验收记录（910B4）

## 环境

- 主机：l00683357debug10（容器，aarch64，openEuler 22.03 SP4，内核 5.10.0-216.0.0.115.oe2203sp4）
- NPU：Atlas 910B4-1（npu-smi 25.0.rc1.1），逻辑设备 0
- CANN：cann-8.5.0（ASCEND_HOME_PATH=/usr/local/Ascend/cann-8.5.0）
- Python 3.11.6 · CMake 3.27.9 · GCC 12.3.1
- KM_SOC=Ascend910B4 · KM_DEVICE=0 · KM_ASCENDC_CMAKE=\<CANN\>/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake（doctor 默认搜索路径在该版本 CANN 不存在，需显式指定）
- 代码：github.com/18liumin/KernelMind @ refactor/kda-npu（首验提交 1e86301）

## 首个错误与根因

1. **merge_mix_obj.sh 静默失败（无任何输出，make Error 1）**：CANN legacy function.cmake 将 ${CMAKE_BUILD_TYPE} 直接拼入 `--build-type`；为空时脚本解析 `shift 2` 失败，在 set -e 下立即退出。修复：configure 时显式 `-DCMAKE_BUILD_TYPE=Release`。
2. **run_kernel 找不到 libkm_kernel.so（rc=127）**：库生成在 build/lib/，宿主可执行在宿主子工程中构建，不继承模板 RPATH。修复：构架完成后把 build/lib 注入 LD_LIBRARY_PATH。
3. **rmsnorm 编译失败**：`Duplicate(v, s/float(n), n)` 触发“cast between floating and unsigned integer variable is not allowed in aicore function”（n 为 uint32_t）。修复：改为 `float(int(n))`（n≤512 无溢出）。

## 改动文件

- src/kernelmind/backends/build.py：cmake configure 增加 `-DCMAKE_BUILD_TYPE=Release`；ASCEND 构建后注入 LD_LIBRARY_PATH。
- src/kernelmind/backends/ascend/codegen.py：mean 归一化 `/float(n)` → `/float(int(n))`。
- runtimes/ascend/CMakeLists.txt：尝试性加入 CMAKE_BUILD_RPATH（实际 RPATH 由宿主子工程决定，该改动对修复非必需，保留无害）。

## CPU 回归

`python3 -m unittest discover -s tests`：Ran 38 tests — OK（skipped=6，按该版本测试定义，6 项为可选 KDA 集成测试）。修复前后一致。

## NPU 五算子精度（seed 828）

|算子|通过宽度|最大绝对误差|
|---|---:|---:|
|add|4/4|3.81e-06|
|reducesum|4/4|2.15e-04|
|rmsnorm|4/4|1.45e-07|
|silu|4/4|1.15e-06|
|softmax|4/4|4.05e-08|

证据：runs/examples-kakgy88p/summary.md 及各子目录 report.json（runs/npu-smoke-z5UdWkF4/examples.log 末行指向）。

## 多核与回放（ReduceSum 搜索）

- 候选含 blocks=4 多核方案并通过精度验收（schedule: {blocks:4, layout:stride, reduction:kahan}）。
- 首验记录数值为基线 105.43、最优 38.52、换 seed 123 回放 37.14。原记录标为 ms，runner.cpp 的 KM_US 和 state.json 的 us 实际以微秒记录。仓库未附原始样本，暂不认定这些数值的单位或加速比。
- 回放 4 宽度 + 多行数 cases 全部 failures=0（max_abs ≤ 9.98e-05）。
- 冒烟脚本内置校验（基线通过 + 多核方案通过 + 换 seed 回放）满足，输出“Smoke passed”。

## 集成复核（本地代码审查，待设备重跑）

首验修复提交为 5c2475a。其构建函数把新库目录插到全局 LD_LIBRARY_PATH 首位。连续构建后再跑基线时，动态链接器可能解析到另一个候选的同名库。这是风险，尚无证据证明首验发生了串用。集成版本改为每次启动前单独传递运行环境，缺少本次库时停止。下一次按 [真机手册](NPU_HANDOFF.md) 核对 timing.json，再执行交错复测。首验记录不覆盖这次改动。

## 未解决项

- 七批复测的原始 samples 未在本记录中展开，详见 search/replay 实验目录的 state.json 与 index.html。
- 计时为宿主机同步墙钟，正式优化需用平台事件/profiler 对照（与手册一致）。
- tools/ascendc.patch 针对 KDA 上游语言注册，与本次构建修复无关。

## 7bae52d 冒烟复测通过

[设备报告](https://github.com/18liumin/KernelMind/issues/1#issuecomment-8185124887)与[补证](https://github.com/18liumin/KernelMind/issues/1#issuecomment-8185547913)记录五算子各四个宽度、多核搜索和 seed 123 回放通过。通过计时的搜索候选为 1、2、4，候选 3 在 verify 失败。库归属依据为冒烟脚本的 ldd 与 samefile 校验，评论中仅展示截断摘要，主线未独立运行 NPU。

ReduceSum 8×512 七批主机同步计时中位数为单核 106.0983 µs、四核 37.8191 µs（seed 42，每批 10 次），四核回放 39.3618 µs（seed 123，每批 30 次）。单形状结果不能外推。[后续交错复测与设备计时](https://github.com/18liumin/KernelMind/issues/3)另行验收。

32012bb 仅更新文档。设备侧补验未覆盖 KM_ASCENDC_CMAKE 时 doctor 自动发现成功。53 项测试中 46 项通过，跳过 6 项 KDA 和 1 项 Docker。

## 5ded7e0 · ReduceSum 四宽度交错复测

[设备端报告](https://github.com/18liumin/KernelMind/issues/3#issuecomment-8185961298)和[配对数据](https://github.com/18liumin/KernelMind/issues/3#issuecomment-8186153559)来自同一次 910B4 实验。复现命令为 `kernelmind run reducesum --backend ascend --jobs 1 --budget 4 --repeats 30 --confirm`。基线 1 核，候选 4 核，均为 stride、kahan、skip_y=false。两者各通过 8 个精度用例。

主线按每轮基线耗时除以候选耗时复算 20 组，核对了启动顺序交替、每组比值和中位数。8 行 FP32 输入下，宽度 64、128、256、512 的主机同步耗时比中位数依次为 1.5385、1.9310、2.0793、2.7197，每宽均为 5 胜。结论限于这次配对数据，主线未在设备上另行复跑。

单独的 msprof 对照记录 8×512 任务时长 94.98 和 28.00 µs。无预热、单次采样，未用于判定。

## 34d57df · 无权重 RMSNorm 四宽度交错复测

[设备端配对数据](https://github.com/18liumin/KernelMind/issues/4#issuecomment-8186739180)来自 910B4、CANN 8.5.0，命令为 `kernelmind run rmsnorm --backend ascend --jobs 1 --budget 6 --repeats 30 --confirm`。设备端报告六项候选各通过八个用例，基线与候选各自加载对应构建库。单核 stride/kahan 基线与四核 range/plain 候选均保留 y 搬运，最大绝对误差分别为 2.8e-7 与 6.2e-7。

主线复算 20 组主机同步配对比，确认各宽度的执行顺序交替且各胜五轮。8 行 FP32、宽度 64、128、256、512 的中位比分别为 1.5857、2.0452、2.7168、3.4996。分核、行分配和归约方式同时变化，无法单独归因于核数。未独立复跑设备。

## ab599fc · Softmax 四宽度交错复测

[设备端配对数据](https://github.com/18liumin/KernelMind/issues/5#issuecomment-8187486655)来自 910B4、CANN 8.5.0，命令为 `kernelmind run softmax --backend ascend --jobs 1 --budget 6 --repeats 30 --confirm`。设备端报告六个候选各八个用例均通过，最大绝对误差不超过 4.1e-8。基线 1 与挑战者 4 分别加载自身构建库，调度由单核 stride/kahan 改为四核 range/plain，均未跳过 y 搬运。

主线对 20 组主机同步耗时复算，全部按顺序交替，每宽均为 5 胜。8 行 FP32、宽度 64、128、256、512 的配对比中位数分别为 1.8593、2.3279、2.9705、3.4596。对照对象是项目单核基线。主线未独立复跑设备。

## 2b81674 · Add 与 SiLU 四宽度交错复测

[Add](https://github.com/18liumin/KernelMind/issues/6#issuecomment-8187910016) 和 [SiLU](https://github.com/18liumin/KernelMind/issues/6#issuecomment-8187910774) 串行执行，命令为 `kernelmind run <add或silu> --backend ascend --jobs 1 --budget 6 --repeats 30 --confirm`。设备端报告每个算子的六个候选均通过八个用例，最大绝对误差分别为 3.8e-6 和 1.1e-6，基线与挑战者各自加载对应库。主线使用报告的搜索中位数复现了候选顺序，独立复算 40 组交错配对，未独立复跑设备。

|算子|入选调度|64|128|256|512|胜场|
|---|---|---:|---:|---:|---:|---:|
|Add|四核 stride，保留 y|1.1470|1.1332|1.1723|1.1506|17/20|
|SiLU|四核 stride，省略 y|1.1725|1.2854|1.1416|1.2144|20/20|

表中为 910B4、CANN 8.5.0、8 行 FP32 下相对项目单核基线的主机同步耗时配对比中位数。Add 前三个宽度各胜四轮，达到门槛。五个算子的结论均不代表与厂商库或端到端服务的对比。

## e675ffd · KDA 精简执行协议（功能验收通过）

[设备端报告](https://github.com/18liumin/KernelMind/issues/7#issuecomment-8188398353)记录 Python 3.11 使用 0fdb470 精简协议在 910B4 上执行 Add。直接提交通过。桥接正例、Sub 负例、再次正例退出码依次为 0、1、0，负例在 verify 被拒绝，下一次同卡租约成功。主线在独立工作区复跑四项本地协议测试通过，[四次提交摘要](https://github.com/18liumin/KernelMind/issues/7#issuecomment-8189750841)与主线复算一致，三次正例匹配仓库 Add，负例匹配仅将 Add 改为 Sub 的副本，四次均为 ascend 后端。

示例为双核，生成基线为单核。直接提交未确认加速，桥接两次确认加速，本次不推断性能差异与桥接有关。未覆盖完整 KDA 工作区或模型生成源码。

## 0098a67 · 完整 KDA 工作区的 Add 功能验证

[设备端报告](https://github.com/18liumin/KernelMind/issues/8#issuecomment-8190292057)使用 910B4、CANN 8.5.0 和固定 KDA 0fdb470，应用 Ascend C 与 Python 3.11 补丁。控制端和 worker 为同一个 Python 3.11.6 解释器启动的不同进程。六项 KDA 测试通过。工作区桥接提交和直接提交均在 ascend 后端通过精度，均未确认加速。主线在独立工作区重新生成单核 Add，核对公开契约和源码摘要与两次提交一致，公开目录没有评测入口。

本轮验证范围为任务加载、工作区创建和脚本提交。未验证设备端两个不同 Python 环境、上游完整 launcher 或安全隔离。

## 0098a67 · Add 离线调度循环续跑

[设备端报告](https://github.com/18liumin/KernelMind/issues/9#issuecomment-8190720031)在 910B4、CANN 8.5.0 和 Python 3.11.6 上使用带两份补丁的完整 KDA。先以 --budget 2 --jobs 2 并行提案、串行评测，再以 --budget 3 --resume 恢复。设备端报告前两项未重跑，新增一项，队列清空，租约无重叠。该结果验证正常退出后的续跑，未模拟真机异常中断。

主线核对 0098a67 到 a65fbc4 仅文档变化，在独立目录复现三个源码摘要、候选 4 的选择和四宽度最低分。候选 1、2、4 分别为 1.0620、1.0889、1.0838，胜出者为 2（两核 range）。编号对应调度菜单，未选 3 属正常行为。此处未重算原始配对计时。

## 543f365 · ReduceSum 到 RMSNorm 的单字段迁移

[设备端证据](https://github.com/18liumin/KernelMind/issues/10#issuecomment-8191442646)来自 910B4、CANN 8.5.0。源搜索使用 seed 42、8 个候选，目标使用 seed 1042。源端 plain 求和失配在目标未复现，目标 plain 和 kahan 都通过精度，因此拒绝精度假设。

速度假设保持 stride、kahan、skip_y=true，仅把 blocks 从 1 改为 8。目标两组精度均通过。主线复算全部 20 组主机同步耗时比，顺序交替，宽度 64、128、256、512 各赢五轮，中位比分别为 1.6321、2.0536、3.0908、3.8860。此结果验证的是具体配置的迁移，不代表搜索效率提升。未全局启用规则。

## 053dfa7 · RMSNorm 等预算搜索对照

[设备报告与配对数据](https://github.com/18liumin/KernelMind/issues/11#issuecomment-8192279046)使用 seed 2042、单任务串行、每组四个候选、30 次重复。两组均在第二项首次低于本组基线耗时的 90%，未观察到更早达标。对照组入选四核 stride/kahan，技能组入选八核 stride/kahan 且省略 y 搬运。搜索阶段分别为 40.4344 和 29.7927 µs，后者低 26.3%。两组分开测量，没有直接交错比较两个入选者。

主线在独立工作区复现八个候选的选择顺序，复算 40 组交错数据。相对各自基线，四宽度中位比分别为 1.5473、1.7611、2.1307、2.7404 和 1.6363、2.0466、3.0795、3.7664。单种子结果不代表普遍收益。

### RMSNorm 等预算复验（ebccd31，910B4 / CANN 8.5.0）

[设备回执 #12](https://github.com/18liumin/KernelMind/issues/12#issuecomment-8193222622) 沿用 #11 的卡片和预算。2043、2045 先跑技能组，2044 先跑对照组。各组独立计时，首达标指正确且耗时低于本组基线 90% 的首个候选。末列取四宽度各自基线与入选者耗时比的中位数中的最小值。

| 种子 | 首达标（技能 / 对照） | 最小中位比（技能 / 对照） |
|---|---|---|
| 2043 | 2 / 3 | 1.8153 / 1.3897 |
| 2044 | 2 / 2 | 1.5091 / 1.6318 |
| 2045 | 2 / 2 | 1.5208 / 1.6044 |

设备报告 24 项精度均通过。主线复现全部选择顺序，核对 12 条库归属记录，复算 120 对交错计时，24 个宽度组均为 5/5 胜。技能仅一次提前达标，另两次最终指标较低。保留手动启用，不据此发布默认策略。

[PR #14](https://github.com/18liumin/KernelMind/pull/14) 合入前，主线在独立工作区用 2ba1886 离线回放上述六组数据，四宽度最小中位比与表格一致。26 项专项测试通过，全套 79 项中通过 72 项、跳过 7 项。此次复核未重新占卡，也不验证精度或动态库来源。

### RMSNorm 同缓冲区三轮回归

[设备端逐轮记录](https://github.com/18liumin/KernelMind/pull/18#issuecomment-8197967667) 使用 aaaa0c2 留存构建产物，910B4、CANN 8.5.0、seed 0、8×512。候选 1 和 2 分别用 1 和 8 个 block，均为 stride、kahan、skip_y=false。两者 A→B→A 三轮最大绝对误差依次为 1.4243e-7、1.3130e-7、1.4243e-7，均无超差元素，退出码为 0。两份库路径核验均为 ok，不证明运行时实际加载。

主线在 macOS 独立回归通过 103 项，跳过 7 项。A/A/A 与 A/B/B 负例分别在第二、三轮被拒。该检查能发现沿用上一轮结果，无法排除按输入内容缓存正确答案，也不提供加速比。

### RMSNorm 混合尺度回归

[设备端逐行记录](https://github.com/18liumin/KernelMind/pull/20#issuecomment-8199574458) 使用 1edd1ea 的 seed 0 输入，复用 #17 的 910B4 单核与八核产物。两候选在 8×512 的八行上均无超差，最大绝对误差 6.44e-7。库路径摘要均为 ok。未重新计时。

主线按现有容差复算正输入元素允许的乘数区间。要同时通过所有行，固定乘数必须至少为 312.49 且至多为 0.010001，两者无交集。此结论针对该输入和单一乘数近似。macOS 回归通过 106 项，跳过 7 项。

### RMSNorm 严格模式续跑

[设备端回执](https://github.com/18liumin/KernelMind/issues/23#issuecomment-8201224414) 基于 ae57117、910B4、CANN 8.5.0，使用 seed 2042、jobs 1、repeats 10。仅采纳纠正命令后新建的实验。预算 1 新建、预算 2 省略严格选项、恢复严格选项续跑的退出码依次为 0、2、0。拒绝时状态文件未变，成功续跑后首行保持不变。

1 和 4 block 候选均为 stride、kahan、skip_y=false。三轮换输入与八行混合尺度的最大绝对误差分别为 2.43e-7 以内和 6.44e-7 以内，均无超差。两个库路径摘要均为 ok。各取得 7 个主机同步计时样本，未做交错确认，不据此报告加速。主线在独立 CPU 工作区复现了退出码、状态保护、调度顺序和明细数量。

### RMSNorm 主机与设备计时对照

[原始摘要](https://github.com/18liumin/KernelMind/issues/24#issuecomment-8202214197)及[补证](https://github.com/18liumin/KernelMind/issues/24#issuecomment-8202441646)复用 #23 两个产物。910B4、CANN 8.5.0、8×512 FP32、seed 2042。主线独立生成四个输入张量，合计 65536 字节，SHA-256 与设备端一致。

| block 数 | 无 profiler 主机同步中位数（µs） | msprof 设备任务中位数（µs） |
|---|---:|---:|
| 1 | 112.6754 | 97.702 |
| 4 | 44.1551 | 25.3205 |

主机取七批每批十次同步调用的单次平均值，再取中位数。设备端独立运行，按 Task Start Time(us) 排序，从 72 个 km_op 任务去除首次预热和末次换输入。主线用七个主机样本及设备端报告的 70 个 Task Duration(us) 中第 35、36 个顺序统计量复算中位数，未读取完整 CSV。两次采集不能逐次配对，差值不能直接解释为启动开销，也不作为加速验收。

[PR #26](https://github.com/18liumin/KernelMind/pull/26) 的离线解析器已通过 33 项专项测试，主线全套 149 项通过、7 项跳过。设备端报告使用 bacb2c5 回放两份留存 CSV，均从 72 项中保留 70 项，中位数与上表一致。主线仅使用合成数据回归，原始 CSV 留在设备端。

### 910B4 利用率字段核对

[设备端核对记录](https://github.com/18liumin/KernelMind/issues/27#issuecomment-8204324949)显示，#24 的 CANN 8.5.0 报告给出逐任务 AIV 管道时间占比，未提供可直接用于调度的带宽与计算利用率。候选 1 的首个任务属于预热，其标量占比 0.923、向量占比 0.009，仅用于说明字段，不能代表稳态。

调度器同时依赖 `bandwidth_pct` 和 `compute_pct`，数值会影响瓶颈分类。现有报告不生成该配置。不得将搬运时间占比当作带宽利用率，或将向量管道时间占比当作计算利用率。未知指标保留缺失。

### RMSNorm 稳态管道时间

[设备端统计](https://github.com/18liumin/KernelMind/issues/28#issuecomment-8204656286)来自 #24 的两份报告，每组保留 70 个任务。下表为逐任务中位数，占比的分母为各自任务的 AIV 时间。

| block 数 | AIV 时间（µs） | 标量时间（µs） | 标量占比（Q1 / 中位 / Q3） | 向量占比中位数 |
|---|---:|---:|---|---:|
| 1 | 97.136 | 93.348 | 93.9% / 96.1% / 96.375% | 0.9% |
| 4 | 24.636 | 23.723 | 96.3% / 96.3% / 96.4% | 1.0% |

设备端报告无缺失，保留了 4 block 组中标量占比 88.1% 的离群任务。主线重新生成源码，确认两组只改变 KM_BLOCKS，平方和均逐元素调用 GetValue 并用 Kahan 累加。管道统计无法单独定位某行代码的耗时，需以固定 4 block 的归约对照检验优化收益。


## 5f51f7f · 官方 aclnnRmsNorm 首次双输出真机精度验收

[设备端回执](https://github.com/18liumin/KernelMind/issues/44#issuecomment-8216162830) 执行审查通过的 56461dd0 对应的官方原型（5f51f7f 下 tools/official_baseline 与 56461dd 逐字节一致），910B4 逻辑卡 KM_DEVICE=0、CANN 8.5.0 aarch64，仅精度不计时，未执行任何模型候选。二进制 SHA-256 前八位 fc0d7561，ldd 显示 libascendcl、libnnopbase、libopapi 均解析本机 CANN lib64，无缺失。

先做 8×64 单位 gamma、epsilon=1e-5 冒烟（一般分布输入），一次通过，y 与 rstd 的最大绝对误差分别为 2.07e-07 与 8.31e-08。此后按宽度 64/128/256/512、行数 1/3/5/7/8 共 20 种形状，每形状五类输入：一般分布 U(-2,2)、全零、微小 U(-1e-4,1e-4)、大常量 100.0、单点突出（仅第 0 行第 0 列为 64.0）。每个输入独立进程运行，独立输出目录，共 100 次。

生成规则固定：种子 = 2042×1000003 + 宽度×101 + 类别序号，行数不参与种子，同一宽度同类输入在各行数下相同（按行截取）。逐项以独立 FP64 参考核对 y 与 rstd，固定 atol=1e-5、rtol=2e-5。100 项全部退出 0，无非有限值，无超差。

| 类别 | 次数 | y 最大绝对误差 | rstd 最大绝对误差 |
|---|---:|---:|---:|
| 一般分布 | 20 | 2.25e-07 | 8.57e-08 |
| 全零 | 20 | 0 | 1.72e-05 |
| 微小 | 20 | 4.20e-09 | 2.70e-05 |
| 大常量 | 20 | 5.00e-10 | 2.19e-10 |
| 单点突出 | 20 | 1.19e-06 | 1.72e-05 |

全部 100 项中 y 最大绝对误差 1.19e-06（宽度 256、行 1、单点突出），rstd 最大绝对误差 2.70e-05（宽度 256、行 7、微小）。后者参考值约 316（epsilon 主导），相对容差约 6.3e-3，远未超差。

独立 Python FP64 复核与原型内置的 C++ host_verify 在 %.9g 打印精度下逐项一致（100/100）。复核必须以落盘的 float32 输入为准：生成阶段的 double 值经 float32 落盘存在舍入，若用落盘前的 double 值做参考会把误差高估至多约 40% 相对量级，本节表格均为落盘输入的复核值。

边界：每次运行为独立进程（aclInit 至 aclFinalize），不是同缓冲换输入，后者需单独审查；与完整官方契约不同——原型使用单位 gamma 与必填 rstdOut 副产物，主输出等价不等于接口等价；本轮无任何计时，按 Issue #44 约定禁止报告加速比。原型注释中 KM_DEVICE 由误写 optional 修正为必填（代码本就必填，未改任何行为）。

## 869f383 · 官方 RMSNorm 同缓冲 A/B/A 四宽度真机验收

[设备端回执](https://github.com/18liumin/KernelMind/issues/48#issuecomment-8217953699) 执行审查通过的 d7e2d88f 的 `rmsnorm_retest`（合入后 refactor/kda-npu 与 d7e2d88 在 tools/official_baseline 下零改动），910B4 逻辑卡显式 `KM_DEVICE=0`、CANN 8.5.0 aarch64，仅精度不计时，未执行任何模型候选。二进制 SHA-256 前八位 7ad8f66f，单次路径 `rmsnorm_official` 前八位 fc0d7561 与 #44 验收一致；ldd 显示 libascendcl、libnnopbase、libopapi 均解析本机 CANN lib64，无缺失。

输入按文档固定规则生成：A=类别 0（一般分布 U(-2,2)），B=类别 5（一般分布、异种子），rows=8，宽度 64/128/256/512，种子 = 2042×1000003 + 宽度×101 + 类别序号。执行前以落盘 FP32 重读值核验 A/B 两项输出验收区间不相交（双侧区间判据，含交换顺序，四个宽度全部成立）。

单进程同流同组缓冲依次 A/B/A 三轮，每轮整段重写 x、以非有限哨兵覆盖 y 与 rstdOut 后重新准备 executor 执行并逐轮同步核验。8×64 冒烟先行通过，随后 8×128/256/512 逐宽度独立新输出目录执行。四个宽度 12 轮全部退出 0，每轮 JSON 如实记录：

| 宽度 | 轮0 (A) y / rstd | 轮1 (B) y / rstd | 轮2 (A) y / rstd |
|---:|---|---|---|
| 64 | 2.07e-07 / 8.31e-08 | 2.46e-07 / 1.15e-07 | 2.07e-07 / 8.31e-08 |
| 128 | 1.78e-07 / 7.74e-08 | 1.25e-07 / 3.65e-08 | 1.78e-07 / 7.74e-08 |
| 256 | 1.81e-07 / 6.82e-08 | 1.80e-07 / 6.55e-08 | 1.81e-07 / 6.82e-08 |
| 512 | 2.25e-07 / 8.57e-08 | 2.06e-07 / 8.06e-08 | 2.25e-07 / 8.57e-08 |

数值为该轮最大绝对误差（y 与 rstd 分列）。同一输入 A 的轮 0 与轮 2 输出文件字节级一致（四个宽度 y 与 rstd 均逐字节相等），复用缓冲未改变结果。

独立核验：落盘 FP32 输入重读后以 FP64 参考另算（与二进制内置 C++ host_verify 完全独立），核对 12 轮的 y 与 rstd 输出文件——长度全部精确（y 为 rows×cols×4，rstd 为 rows×4），非有限值 0，超差 0；12 轮合计最大绝对误差 y 2.46e-07、rstd 1.15e-07，均远低于固定契约容差（atol=1e-5、rtol=2e-5）。

复现命令（`KM_DEVICE` 显式指定获分配的空闲卡，每宽度独立新目录，OUT_DIR 需预创建后传入）：

```sh
cmake -S tools/official_baseline -B build/official_baseline -DCMAKE_BUILD_TYPE=Release
cmake --build build/official_baseline --target rmsnorm_retest
# 按 docs/OFFICIAL_BASELINES.md 生成 input_A.bin（类别 0）/ input_B.bin（类别 5）后：
OUT_DIR="$(mktemp -d)" || exit 1
KM_DEVICE="${KM_DEVICE:?指定已分配空闲卡}" build/official_baseline/rmsnorm_retest input_A.bin input_B.bin 8 512 "$OUT_DIR"
# 三轮各输出一行 JSON；OUT_DIR 写入 y_round{0,1,2}.bin / rstd_round{0,1,2}.bin
```

边界：executor 由每轮重备（CANN 8.5.0 无公开销毁接口，三轮为限）；输出目录须预先存在，二进制不创建目录（须核对退出码和全部输出文件，失败时可能留有部分记录）；本轮无任何计时，按 Issue #48 约定禁止报告加速比。
