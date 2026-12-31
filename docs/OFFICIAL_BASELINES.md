# M6 · 910B4 官方接口矩阵与 RMSNorm 对照原型

针对五个 FP32 任务（`add`、`reducesum`、`rmsnorm`、`silu`、`softmax`），在获准的 910B4 / CANN 8.5.0（aarch64-linux）环境**只读**核对本机 aclnn 头文件、`libopapi.so` 导出符号可查文档，整理接口矩阵。本页初版仅离线核对与官方原型编译、链接归属核验，**不启动设备执行**，不执行任何模型产物，不改默认路径。

## 接口核对方式

- 头文件：`$ASCEND_HOME_PATH/include/aclnnop/aclnn_<op>.h`（两段式：`…GetWorkspaceSize` + 执行段）；
- 导出符号：仅对官方库 `libopapi.so` 运行 `nm -D`（只读，不执行被检对象）；
- 结构化数据：`tools/official_baseline/__init__.py` 的 `OFFICIAL_MATRIX`；离线测试 `tests/test_official_baseline.py` 校验矩阵完整性、五任务头文件双段签名、`libopapi.so` 双段导出。

## 官方接口矩阵

| 任务 | 官方接口 | 第一段（workspaceSize） | 第二段（执行） |
|---|---|---|---|
| add | `aclnnAdd` | `aclnnAddGetWorkspaceSize(self, other, alpha, out, …)` | `aclnnAdd(workspace, …, stream)` |
| reducesum | `aclnnReduceSum` | `aclnnReduceSumGetWorkspaceSize(self, dims, keepDims, dtype, out, …)` | `aclnnReduceSum(…)` |
| rmsnorm | `aclnnRmsNorm` | `aclnnRmsNormGetWorkspaceSize(x, gamma, epsilon, yOut, rstdOut, …)` | `aclnnRmsNorm(…)` |
| silu | `aclnnSilu` | `aclnnSiluGetWorkspaceSize(self, out, …)` | `aclnnSilu(…)` |
| softmax | `aclnnSoftmax` | `aclnnSoftmaxGetWorkspaceSize(self, dim, out, …)` | `aclnnSoftmax(…)` |

逐任务口径（dtype/轴/布局/广播/输出/副产物/缺口）见 `OFFICIAL_MATRIX`，测试强制缺口如实列出。摘要：

- **add**：元素级，ND 行主序，同形输入；官方广播语义支持不等形状（任务只用同形）。缺口：`alpha` 必填（单位标量 1.0，额外标量分配），主输出即任务公式。
- **reducesum**：`dims` IntArray 末轴，`keepDims` 可选，`dtype` 必填（ACL_FLOAT）。缺口：任务行输出 `(rows, 1)` 与 `keepDims=True` 的布局等价、`keepDims=False` 的 `(rows,)` 形状归约，须在后续数值运行确认（本轮不运行）。
- **rmsnorm**：末轴归一，`x` `(rows, cols)`，`gamma` `(cols,)` 按行广播，`epsilon` double。**`gamma` 必填**（任务无缩放 → 单位 gamma，`cols` 个 1.0，额外分配与填充）；**`rstdOut` 为必填副产物**（`rows` 个 float，额外分配），即使任务只消费 `y`。主输出等价（`y = x·rstd·gamma`，`gamma=1` 即任务公式）**不代表完整接口等价**：gamma 与 rstd 是官方接口要求的额外工作量。
- **silu**：元素级，同形 ND。官方核内 `exp` 实现细节头文件不可见，数值界只能在后续运行中界定。
- **softmax**：`dim` int64（末轴，负索引按官方语义）。核内最大值减法策略与累加次序不可见，同理。

**通用缺口**：头文件不给出核内累加次序与数值实现，仅靠头文件无法证明数值等价；本轮不运行设备，等价性留待后续验收（见下）。`nm -D` 只证明符号存在，不证明语义。

## RMSNorm 官方原型（tools/official_baseline/rmsnorm_official.cpp）

独立可执行原型，按两段式调用 `aclnnRmsNorm`：单位 gamma、`epsilon=1e-5`、`yOut`/`rstdOut` 双输出；主机侧 FP64 参考按任务公式 `x/sqrt(mean(x*x)+1e-5)` 逐元素核对，输出 `max_abs_y` / `max_abs_rstd` 与脱敏摘要 JSON。主机侧先做形状校验（rows/cols 正整数、上限保护）与非有限值扫描，**错误形状、NaN/Inf 输入在任何设备调用前退出非零，不产生计时**。`KM_DEVICE` 环境变量选择逻辑卡。

本轮仅编译与链接归属核验，**未在设备上执行**。

### 编译（只编译，不运行）

```sh
cd <仓库根>
cmake -S tools/official_baseline -B build/official_baseline \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/official_baseline --target rmsnorm_official
ldd build/official_baseline/rmsnorm_official   # 归属核验：libascendcl.so / libopapi.so 须解析到本机 CANN 目录，无 not found
```

或显式：`KM_OFFICIAL_BUILD=1 PYTHONPATH=src python3 -m unittest -v tests.test_official_baseline`（执行含编译与 ldd 归属的测试，不运行二进制）。

## 后续验收设计（待复审后才执行）

同卡、同输入、同流，逐条：

1. **形状**：8 行与尾行（rows=8）配 `cols ∈ {64, 128, 256, 512}`；含换输入（A→B→A 三段）与 OOD 行（全零 / epsilon 主导 / 大常量 / 单点突出，取自现有 `verify.py::ood_rows`）。
2. **参考**：FP64 主机参考先逐元素 `max_abs` / `mean_abs`，先精度后计时；`rstdOut` 一并核对。精度不过禁止计时。
3. **计时边界分栏**（缺一不可）：workspace 申请（`GetWorkspaceSize` + `aclrtMalloc`）、准备（H2D 拷贝）、预热、`aclrtSynchronizeStream` 同步、D2H 拷贝、计时区间。**主机同步**与**设备事件（event）计时**分栏各自记录；对比仅在同等分栏内进行。
4. **对照**：官方原型与本项目基线/候选经复审后才跑同口径交错配对（沿用交错配对协议）；**任何一侧错误形状、非有限输出或检查未过即不可比，禁止计算加速比**（`official_baseline.acceleration_ratio` 对不可比返回空）。主输出等价不构成完整接口等价结论，不作知识或质量归因。

## 同缓冲 A/B/A 复测模式（Issue #46，待复审后才执行）

`tools/official_baseline/rmsnorm_retest.cpp` 为官方原型新增显式复测模式，单次路径 `rmsnorm_official` 保持不变。协议：

1. **单进程同流**：一次 `aclInit`/`aclrtSetDevice`/`aclrtCreateStream`，同一 `x`/`gamma`/`y`/`rstd` 设备缓冲被 A→B→A 三轮复用，不重复申请。
2. **每轮重写与哨兵**：每轮将当轮输入整段 H2D 重写 `x`，并以非有限哨兵（quiet NaN）整段覆盖 `y` 与 `rstdOut` 两个输出——内核未改写的输出不可能通过有限性先行的核验。
3. **逐轮重备 executor**：每轮重新调用 `aclnnRmsNormGetWorkspaceSize` 取新 executor 与 workspace 尺寸（workspace 缓冲按需增长、复用），随后 `aclnnRmsNorm` 执行、`aclrtSynchronizeStream` 同步。
4. **逐轮独立核验**：D2H 取回两项输出，以**实际 FP32 输入**的 FP64 参考、固定契约容差（atol=1e-5、rtol=2e-5）核验（`host_verify.h`，有限性先于容差）。任何失败立即停止并打印轮次与脱敏误差计数，退出非零。
5. **A/B 可区分前置检查（双侧区间不重叠）**：启动即用 FP64 参考核对 A/B 两项参考的**验收区间均不相交**——至少一个 `y` 元素与至少一个 `rstd` 元素满足 `|ref_a − ref_b| > tol(ref_a) + tol(ref_b)`，其中 `tol(v)=atol+rtol*|v|`（固定契约容差）。单侧比较不够：两组区间若仍有重叠，同一份输出可在两轮都通过核验（近同输入反例）。仅取反（rstd 相同）、仅缩放（y 尺度不变性）、近同输入、完全相同的输入一律拒绝，不做任何设备工作。

**输入生成规则（衔接 #44 原始规则）**：#44 沿用的类别编号为 0=一般分布 U(-2,2)、1=全零、2=微小 U(-1e-4,1e-4)、3=大常量 100.0、4=单点突出；种子 = 2042×1000003 + 宽度×101 + 类别序号（行数不入种子）。复测取 `A = 类别 0`、`B = 类别 5`（新增：一般分布 U(-2,2)，同规则种子、类别序号取 5），两者无取反/缩放关系；二进制启动时会再次核验可区分性，不依赖生成器自觉。

**可复现命令**（待复审授权后在指定空闲卡执行）：

```sh
cmake -S tools/official_baseline -B build/official_baseline -DCMAKE_BUILD_TYPE=Release
cmake --build build/official_baseline --target rmsnorm_retest
# 生成 A/B（rows=8，cols ∈ {64,128,256,512}）后，显式使用获分配的卡与全新输出目录，
# 不回退默认卡 0、不复用旧输出目录：
KM_DEVICE="${KM_DEVICE:?must be the explicitly assigned idle card}" \
OUT="$(mktemp -d)" \
build/official_baseline/rmsnorm_retest input_A.bin input_B.bin 8 512 "$OUT"
# 三轮各输出一行 JSON；$OUT 写入 y_round{0,1,2}.bin / rstd_round{0,1,2}.bin
```

**主机负例**（`host_verify_test.cpp`，直接测试真实 C++ 校验路径，host-only）：旧 `y`（上一轮输出配本轮参考，有限但超差）、旧 `rstd`（同前针对 rstd）、未写输出（哨兵 NaN 残留，计入 non_finite）分别必败；可区分性含取反/缩放/相同三组负例与一组正例。

**已知缺口**：executor 由每轮 `GetWorkspaceSize` 新建、无公开销毁接口（CANN 8.5.0 头文件未提供），原型以三轮为限；不计时，不与任何模型候选同跑。

## 官方 RMSNorm 绝对耗时采集模式（Issue #50，待复审后才上机）

`tools/official_baseline/rmsnorm_timing.cpp` 为独立计时原型，单次路径 `rmsnorm_official` 与同缓冲路径 `rmsnorm_retest` 均保持不动。协议：

1. **固定口径**：官方完整双输出 y+rstd、单位 gamma、rows×cols FP32 输入；计时输入为 A，另取已验证的 B 用于计时后换入核验（A 计时前核验、B 计时后核验，任一失败该轮全部样本无效）。
2. **executor 生命周期（已核对昇腾官方文档，CANN 8.5.0）**：本工具不开启 executor 复用（不调用 `aclSetAclOpExecutorRepeatable`）。按官方文档《aclDestroyAclOpExecutor》："对于非复用状态的aclOpExecutor，调用一阶段接口aclxxXxxGetWorkspaceSize时框架会自动创建aclOpExecutor，调用二阶段接口aclxxXxx时框架会自动释放aclOpExecutor，无需手动调用本接口释放"；仅复用状态才需显式 Destroy。因此本工具**绝不调用 `aclDestroyAclOpExecutor`**：每次迭代完整走 GetWorkspaceSize（框架自动创建）→ 执行（框架自动释放）→ 同步，不存在手动销毁相位（无 `destroy_us`）。
3. **计时边界（双时钟，单位一律 µs，声明于每行 JSON 的 `timing_boundaries` 字段）**：
   - `prep_us`：主机 steady_clock，仅包 aclnnRmsNormGetWorkspaceSize（executor 框架自动创建）；
   - `workspace_alloc_us`：仅 workspace 需扩容时的分配耗时，不需分配记 0.0，扩容次数单列；
   - `event_record_us`：两次 `aclrtRecordEvent`（start/end）调用墙钟之和，即事件对插入本身的主机开销；
   - `invoke_wall_us`：主机 steady_clock，仅包异步 `aclnnRmsNorm` 提交——**明确声明仅为异步提交耗时，不是同步延迟**（同步完成耗时见 `sync_us` 与 `round_wall_us`）；
   - `invoke_event_us`：设备时间——同流事件对夹住 aclnnRmsNorm，同步后取 `aclrtEventElapsedTime`（ms×1000）；
   - `sync_us`：仅包 `aclrtSynchronizeStream`；
   - `round_wall_us`：连续主机墙钟，从 start 事件插入前起算至同步完成为止（含事件插入、提交与同步）；
   - `copy_out_us`：仅包 y 与 rstd 的 D2H 拷贝。
   组内固定 3 次预热，预热走同一管线、样本单列（`warmup_prep_us` / `warmup_event_record_us` / `warmup_invoke_event_us`），绝不混入正式样本。
4. **有效性门控与发布契约**：每次计时迭代后即做 FP64 host_verify（实际 FP32 输入、固定契约容差、有限性先行）；**全部组记录先缓冲在内存，仅当计时后换入 B 的后验核验通过才发布到 stdout**——后验失败时打印 stderr 诊断并以非零退出，**零有效样本发布**（"N buffered group records discarded, zero valid samples published"）。核验失败或任一样本非有限/为负/计数不符同样立即停止。
5. **采样规模**：`GROUPS`（默认 5）组 × `ITERS`（默认 30）次逐宽度采集；每行 JSON 保留原始样本数组、单位（`"us"`）、组号、行宽、设备号、SoC 名与 ACL 版本摘要。
6. **仅绝对耗时**：禁止与任何单输出实现比较、禁止加速比；`tools/official_baseline/__init__.py` 提供离线复核——`validate_timing_group`（元数据类型严格校验：非布尔整型计数、非空字符串、`units == "us"`、每相位样本数恰为 `iters`、预热样本数恰为 `warmup_iters`、全部样本有限非负、`invoke_event_us` 至少一个正样本，缺失/NaN/Inf/负值/计数不符一律 ValueError）、`timing_phase_stats`（只产 min/median/mean/max 绝对统计不产比值）、`publish_timing_records`（镜像二进制发布门：后验失败返回空列表）、`audit_timing_batch`（整批审计：非空、每宽度至少 5 组、组号恰为 0..N-1 不重不缺、每组恰 30 次迭代、device/soc/acl_version 全批一致）。

**复现四宽度计时**。仅在获分配的空闲卡执行。先按 A/B 复测规则为每个宽度准备 8 行 FP32 输入，分别放在 `$INPUTS/<宽度>/input_A.bin` 和 `input_B.bin`。仅需冒烟时执行 64 宽度并使用 `audit_timing_batch`。正式报告必须通过 `audit_timing_matrix`，每组使用 A、预热 3 次、计时 30 次，每宽度至少 5 组。任一进程失败则整批作废。

```sh
set -eu
export KM_DEVICE="${KM_DEVICE:?assigned idle card required}"
: "${INPUTS:?input directory required}"
cmake -S tools/official_baseline -B build/official_baseline -DCMAKE_BUILD_TYPE=Release
cmake --build build/official_baseline --target rmsnorm_timing
OUT="$(mktemp -d)"
echo "$OUT"
for w in 64 128 256 512; do
    mkdir "$OUT/$w"
    build/official_baseline/rmsnorm_timing "$INPUTS/$w/input_A.bin" "$INPUTS/$w/input_B.bin" 8 "$w" 5 30 "$OUT/$w" >"$OUT/$w.jsonl" 2>"$OUT/$w.log"
done
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "tools")
import official_baseline as ob
records = []
for width in (64, 128, 256, 512):
    with (Path(sys.argv[1]) / f"{width}.jsonl").open() as stream:
        groups = ob.audit_timing_batch([json.loads(line) for line in stream])
    if any(r["cols"] != width for r in groups):
        raise ValueError("file width mismatch")
    records.extend(groups)
for rec in ob.audit_timing_matrix(records):
    stats = ob.timing_phase_stats(rec)
    print(rec["cols"], rec["group"], stats["round_wall_us"], stats["invoke_event_us"])
PY
```

## 测试

`tests/test_official_baseline.py`（全离线）：矩阵完整性与缺口如实性、形状/非有限/加速比门控、文档齐备性、本机 CANN 存在时的只读头文件双段签名与 `nm -D` 导出核验（无 CANN 自动跳过）、`KM_OFFICIAL_BUILD=1` 时的编译 + `ldd` 链接归属测试（仅授权主机）。运行：`PYTHONPATH=src python3 -m unittest discover -s tests -p test_official_baseline.py`。

链接口径：libascendcl + libnnopbase（`aclCreateTensor` 所在）+ libopapi；头文件用 `$ASCEND_HOME_PATH/include`（`acl/acl_base.h`、`acl/acl_rt.h`、`aclnnop/aclnn_rms_norm.h`）。
