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

## 离线核对动态库归属

在保留构建产物的机器上运行 `python tools/verify_ldd.py RECORD.json`。输入为单个对象或非空数组。每条记录包含正整数 `candidate`、由复核者指定的可信运行根目录 `run_root` 和预先采集的 `ldd_text`。请独立核实根目录来源，勿直接信任外部记录中的路径。原始文件仅保留在本地。

工具核对 `<run_root>/<candidate>/build/lib/libkm_kernel.so`。根目录允许别名，根内各级不能是符号链接。候选编号不符、缺失文件、重复记录行或未找到库时判为 invalid，批次退出码为 1。只分享脱敏摘要。ok 仅表示记录与现存文件路径一致，无法证明运行时实际加载了哪个库。

[PR #16](https://github.com/18liumin/KernelMind/pull/16) 的 94e9d16 在 macOS 上通过 27 项专项测试，包括根别名与反向链接。全套 106 项中通过 99 项，跳过 7 项。设备端另报告 #11 的四条留存记录回放通过，跨运行负例被拒绝。

## 2026-12-30 · v1.5 · swap3 可选 A→B→A 三段正确性回归

按主线 Issue #17 续审意见，runner 与验证侧新增可选三段换输入回归：`runtimes/ascend/runner.cpp` 接受第五个可选参数 swaps（0..2），在同一进程、同一 aclrtMalloc 设备缓冲内按轮改写输入并重 launch，逐轮 aclrtSynchronizeStream 后全量输出；默认调用（三或四个参数）的计时协议与输出长度不变。`src/kernelmind/judge/verify.py::swap3` 为 RMSNorm 专项回归：A=(x,y)、B=(roll(x)*0.5,-y) 参考输出显著不同，三轮各独立全量核对，任意一轮复用陈旧结果即拒绝；`tests/test_meta.py` 覆盖 A/B/A 通过、A/A/A 第二轮失败、A/B/B 第三轮失败、CPU 端到端三段协议与原 Add stale 负例。910B4 上两候选（baseline blocks=1 与 multicore blocks=8）真机回放三轮全过（形状 8×512，逐轮最大绝对误差约 1.3e-07~1.4e-07，超差元素 0），退出码 0；两候选 #16 工具脱敏库摘要均 verdict ok。全套 110 项、103 项通过、7 项跳过（通过数已扣除跳过项）。


## 2026-12-30 · v1.6 · check_ood 可选分布外行数量级回归

按主线 Issue #19 意见，`src/kernelmind/judge/verify.py` 新增可选离线用例 `ood_rows`/`check_ood`：单个 8×512 张量内混合八行五类数量级——全零行（rms=0，输出恒 0）、epsilon 主导行（rms≈1e-6 << eps=1e-5，参考增益≈316）、普通行（rms≈1）、大常量行（rms=100，增益≈1/100）、三点突出行（零行内 ±80 三点，rms≈6.1）与单点行（整行恰一个非零值 64，构造时断言非零数量），另有 1e-3 与 10 两行补充尺度；固定种子逐行可复现，各行按 mean(x²) 与 ε（1e-5）的关系文档化（等价于 RMS 与 √ε≈0.00316 比较），容差（atol=1e-5、rtol=2e-5）见 `ood_rows` docstring。`check_ood` 走 runner 默认两参数协议（计时路径不变），全量输出对逐行参考按任务容差核对，`results` 收集逐类 max_abs 与超差数。任何以固定系数替代逐行 RMS 的核对该用例必拒：epsilon 行需要增益≈316 而大常量行需要≈1/100，单一系数无法同时满足。`tests/test_meta.py` 覆盖通过正例（参数/payload/逐类结果断言）、显式固定系数负例（全局系数输出在 epsilon 行被拒）与 CPU 端到端正例。全套 113 项、106 项通过、7 项跳过（通过数已扣除跳过项）。


## 2026-12-30 · v1.7 · 严格校验选项（RMSNorm 候选计时前联合校验）

按主线 Issue #21 意见，`src/kernelmind/judge/evaluator.py` 新增 `strict_gate()`：显式开启后在常规正确性关卡（verify/holdout/stress/private）全部通过之后、`benchmark` 计时之前，依次执行 `swap3`（同缓冲 A→B→A 换输入回归，阶段 `strict_swap3`）与 `check_ood`（分布外行数量级回归，阶段 `strict_ood`），逐项结果记入 `row["strict_swap3"]`/`row["strict_ood"]`；任一失败即把失败阶段记入 `row["stage"]` 并中止，`samples`/`us` 不产生，该候选不计时、不入选。非 rmsnorm 任务开启该选项时在 `strict` 阶段明确拒绝。

**用法**：`python -m kernelmind.workflows.search rmsnorm --strict ...`（`src/kernelmind/workflows/search.py` 新增 `--strict` 开关，写入 `state["strict"]`；其余调用方不设置该键即维持原默认路径）。**默认不变**：选项关闭时评估流程、计时协议与输出逐项不变（有默认兼容测试断言 strict 不被调用 且原有路径照常通过）。

**旧 runner 兼容边界**：`swap3` 依赖带可选 `swaps` 第五参数的 runner（8bb85be 起随源码分发，`build()` 从当前 `runtimes/ascend/runner.cpp` 复制编译）；用 8bb85be 之前旧 runner 预构建产物的流程在 `strict_swap3` 阶段以 rc≠0 失败并阻止计时——如需兼容旧 runner 请勿开启该选项。`check_ood` 走默认两参数协议不受影响。

**测试**：`tests/test_strict.py` 6 项——默认关闭时 strict 不调用且原路径通过、开启后 swap3/ood 先于计时调用、swap3 失败阻止计时（阶段 `strict_swap3`）、ood 失败阻止计时（阶段 `strict_ood`）、非 rmsnorm 明确拒绝（阶段 `strict`）、CPU 端到端（真实核 + 真实 verify/swap3/check_ood 全过且 sample 正常计时标记 passed）。全套 119 项、112 项通过、7 项跳过（通过数已扣除跳过项）。


## 2026-12-30 · v1.8 · strict 选项复审修复（CLI 前置拒绝与续跑一致性）

按主线对 93b7633 的复审意见（PR #22）修复两点，默认路径与既有测试不变：

1. **续跑 strict 模式一致性**：`--resume` 时在读到旧 state 后立即校验 `state.get("strict", False) != a.strict` 即 `p.error("repeat the original --strict setting when resuming; switching strict mode requires a fresh run")`，沿用 `--team` 的显式一致规则；位于任何状态写入、编译与确认之前，拒绝时原 state.json 逐字节不变。旧状态缺 `strict` 键视为 false。四种情况：普通→严格拒绝、严格→普通拒绝、严格→严格放行、旧状态（缺键）普通续跑放行。
2. **非 rmsnorm 前置拒绝**：`kernelmind run <task> --strict`（task 非 rmsnorm）在参数解析阶段直接 `p.error("--strict only supports rmsnorm")`，先于运行目录创建、提案与编译；`evaluator.strict_gate()` 的防御检查保留。

**CLI 回归测试**：`tests/test_cli_strict.py` 4 项——非 rmsnorm `--strict` 参数期拒绝且无目录创建；三种不匹配续跑（普通→严格、严格→普通、旧缺键→严格）拒绝且原 state 逐字节不变；严格→严格续跑放行并真实执行（行含 strict_swap3/strict_ood 或 passed）；旧缺键普通续跑放行。另有端到端复现：先 `run rmsnorm --budget 1 --repeats 1` 再 `--resume --strict` 被拒、state 不变；`run add --strict` 参数期拒绝。

**续跑用法**：续跑须重复原 `--strict` 设置；切换严格模式（含旧无键实验引入严格）请新开实验目录，避免旧候选未经严格校验进入严格排名。全套 123 项、116 项通过、7 项跳过（通过数已扣除跳过项）。


## 2026-12-30 · v1.9 · 离线解析 msprof op_summary（单设备单流 km_op）

按主线 Issue #25 意见新增 `tools/parse_op_summary.py`：仅用标准库离线读取已导出的 msprof op_summary CSV，不执行任何程序、不重跑采集、不触碰在线判定与计时排名。限定单设备、单流、固定目标算子 km_op（Op Name/OP Type）与 AI_VECTOR_CORE（Task Type）；必列列名与单位严格匹配（`Device_id`、`Task ID`、`Stream ID`、`Op Name`、`OP Type`、`Task Type`、`Task Start Time(us)`、`Task Duration(us)`），缺列或单位被改名即拒绝；Task Start Time(us) 按数值排序且须唯一无歧义，Task Duration(us) 须为有限正值；任务总数必须等于 7×repeats+2（预热 1 次 + 7×repeats 次计时 + 换输入 1 次），按首尾去除预热与换输入后对剩余 Task Duration(us) 输出中位数与有效数量。

用法：`python tools/parse_op_summary.py <op_summary.csv> --repeats 10`。成功输出单行脱敏 JSON，如 `{"repeats": 10, "task_count": 72, "valid_count": 70, "median_duration_us": 97.702}`；失败输出固定原因并退出码 1（cannot read csv / missing columns / unit mismatch / empty csv / unexpected op / multiple devices / mixed stream / duplicate or ambiguous start time / non-finite value / invalid number / non-positive duration / unexpected task count），错误输出不回显输入文件中的任何数值或路径。

`tests/test_parse_op_summary.py` 23 项合成乱序数据测试覆盖正常分支（repeats 10/3 乱序精确中位数与有效数断言、字段空白填充容差、逆序等价）与全部拒绝分支（缺列、单位改名、空文件、不可读、非目标算子名/算子类型/任务类型、多设备、混流、重复开始时间、非有限开始时间或时长、非法数值、非正时长、数量过少/过多）及 CLI 行为（成功退出 0、失败退出 1 且输出脱敏、缺 `--repeats` 拒绝）。全套 146 项、139 项通过、7 项跳过（通过数已扣除跳过项）。设备端回放 #24 两个留存 op_summary：各 72 任务、有效 70、中位 97.702 与 25.3205 µs，与 #24 回执一致；原始 CSV 仅保留在设备端。


## 2026-12-30 · v1.10 · op_summary 解析复审修复（重复列/行宽/空标识/坏文件/中位数溢出）

按主线对 PR #26（b423bdd）与 #25 派发意见的复审修复，默认输出协议不变，`tools/parse_op_summary.py` 修正五点：

1. **重复必需列**：表头中任一必需列出现不止一次即拒绝（`duplicate columns`），消除 csv.DictReader 对重名列静默覆盖（一列填 1、另一列填 999 时误收后者为中位数来源）的盲区。
2. **行宽**：每条数据行字段数必须与表头一致（`row width mismatch`），多余或缺失字段均拒绝。
3. **必需标识非空**：Device_id / Task ID / Stream ID 等必需列留空即拒绝（`empty required field`）。
4. **坏文件捕获**：读取阶段统一捕获 `OSError`、`UnicodeDecodeError` 与 `csv.Error`（如超限字段），以固定错误 `cannot read csv` 退出，不回显路径或文件内容。
5. **中位数溢出**：中位数改为溢出安全计算（偶数个取 `lo + (hi - lo) / 2`，输入先按数值排序），并在最终结果非有限时报固定错误 `median overflow`；`1e308` 级时长输出保持标准 JSON（不再出现 `Infinity`）。

新增负例与边界测试：重复必需列（双 Task Duration(us) 回归）、行宽多/少一字段、Device_id/Stream ID/Task ID 空/空白、非法编码字节、超限字段、`_median` 安全配对；CLI 测试断言 1e308 等长场景输出可被严格 `json.loads`（`parse_constant` 拒绝非标准常量）解析且中位数有限。专项 33 项全过；全套 156 项、149 项通过、7 项跳过（通过数已扣除跳过项）。设备端回放 #24 两个留存 op_summary 不变：各 72 任务、有效 70、中位 97.702 与 25.3205 µs。
## v1.11 — Experimental vector-reduction RMSNorm candidate (Issue #29) — SUPERSEDED by v1.12 (PR #30 review fixes)

`codegen.generate` accepts `reduction="vector"` for the RMSNorm plan: the mean
step calls `WholeReduceSum<float>` (CANN 8.5.0
`asc/include/basic_api/kernel_operator_vec_reduce_intf.h`; lowers to the `vcadd`
vector-reduction instruction on Ascend910B via
`asc/impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h`) instead of the
element-wise scalar Kahan loop. The three candidates differ only in the
reduction (vector / kahan / plain) under the fixed audited schedule
`blocks=4, layout=stride, skip_y=False`.

Boundaries and protocol:

- The explicit `uint64_t mask[2]` overload is used with `repeatTime=ceil(n/128)`,
  `srcRepStride=16` (32B units), `dstRepStride=1`; one float is produced per
  repeat and combined over at most 4 repeats. The int32 "mask count" overload is
  a bit-mask on 910B with shift UB for counts above 128 (see
  `kernel_utils_struct_param.h`) and is deliberately not used.
- Widths: the vector candidate supports n in {64,128,256,512} only. A kernel
  guard returns early on other widths, leaving the runner's NaN-initialised
  output intact, so unsupported inputs fail tolerance checks instead of
  producing wrong numbers. No tails: every audited width is a whole number of
  128-element repeats.
- Kahan compensation does not apply to the hardware reduction; the vector
  candidate is plain hardware-order summation. Tolerances are unchanged.
- Not wired into any default path: `selection.space` still only offers
  kahan/plain, and unknown reductions are rejected, so search, submit and
  evaluation cannot reach the vector option. `tools/gen_vector_experiment.py`
  is the only entry point.
- Offline regressions (`tests/test_codegen_vector.py`): golden sha256 for
  default kahan/plain generation captured at c88d74a (byte-for-byte unchanged),
  vector structure assertions, sum/max plan rejection, search-space exclusion,
  and CPU end-to-end runs of the generated vector source on all four audited
  widths plus the NaN-rejection width.

## v1.12 — PR #30 review fixes: fp32 64-bit mask, V->S sync, entry isolation

Mainline review of PR #30 (comment 8205702522) found three defects in the
v1.11 vector candidate; all three are fixed and v1.11's parameter choices
(128 fp32 per repeat, mask high word set) are retired.

1. **fp32 reduction range is 64 elements per repeat, not 128.** CANN's own
   built-in operators fix `ELEM_PER_REP_FP32 = 64`
   (`opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/norm_common/
   reduce_common.h`); `vcadd` (the 910B lowering of `WholeReduceSum`) reduces
   at most 64 fp32 elements per repeat selected by the low 64 mask bits. The
   generated call is now `mask[2] = {~0ULL, 0ULL}`,
   `repeatTime = n / 64` (1..8 for the audited widths, within the 0..255
   wrapper range check), `srcRepStride = 8` (32B units: 8 blocks of 32B = 64
   fp32 per repeat), `dstRepStride = 1` (4B units, one float per repeat). The
   high mask word has no valid fp32 element bits and is zero. The CPU shim no
   longer sums both mask words (which masked the 128-per-repeat error): it
   counts only `mask[0]` bits, so an illegal call produces a wrong CPU result
   and fails tests.
2. **Explicit V->S sync before the first scalar read.** `vcadd` retires on
   `PIPE_V` while the <= 8-step combine reads the destination via `GetValue`.
   Following the CANN built-in pattern (`set_flag`/`wait_flag` with an event
   from `GetTPipePtr()->FetchEventID(HardEvent::V_S)`, as in
   `reduce_common.h` before `src_local.GetValue(0)`), the same event pair is
   emitted between `WholeReduceSum` and the first `GetValue`. The per-op
   `PipeBarrier<PIPE_ALL>` emitted after every op covers the later in-place
   reuse of the destination slot by `Duplicate` (dst and src never overlap).
3. **Experimental entry isolated.** Plain `codegen.generate` now rejects
   `reduction="vector"` for *every* plan (v1.11 silently accepted `add` with
   no reduction, and `run --replay` could forward an external schedule into
   `generate`). The only producer is
   `codegen.generate_vector_experiment()`: fixed to the rmsnorm baseline plan
   (no external plan is accepted) and to the agreed schedule
   `blocks=4/stride/skip_y=False`; `tools/gen_vector_experiment.py` uses it
   for the vector candidate. Search/selection space still offers only
   kahan/plain.

Regressions (`tests/test_codegen_vector.py`, 15 items): golden sha256 pins
default kahan/plain generation byte-for-byte at c88d74a; entry-isolation
rejections (rmsnorm / add / reducesum via plain `generate`, fixed schedule);
structure assertions including the V->S ordering (call < set_flag < wait_flag
< GetValue); CPU end-to-end on all four audited widths; the mainline-required
segment test (every 64-element segment holds a unique non-zero value, all
four widths — fails if any segment is skipped); a negative control proving
the legacy 128-per-repeat parameters now FAIL on the CPU shim; the NaN
rejection width. Full suite: 171 items, 164 pass, 7 skipped.
