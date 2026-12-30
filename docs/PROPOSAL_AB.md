# M5 · 启用与禁用知识的源码提案离线配对审计

`tools/compare_proposals.py` 对两份**本地**提案目录做只读配对审计：第一份禁用知识、第二份启用。不调用模型、不联网、不编译、不执行候选源码。

```sh
python3 tools/compare_proposals.py runs/demo/000001 runs/notes-demo/000001
# 可选：提供原始卡库，复核知识命中记录
python3 tools/compare_proposals.py --knowledge cards.json runs/demo/000001 runs/notes-demo/000001
```

不带 `--knowledge` 时行为与既有版完全一致。

## 可选 --knowledge FILE（复核原始卡库与命中记录）

提供原始卡库时，按启用侧提案记录的 task/stage/soc/cann 调用 `kernelmind.knowledge.select` 重算：文件 SHA-256 与前三张命中卡，并与提案 `knowledge` 记录中的**完整有序卡片列表逐字段**核对。摘要不一致、无命中、命中集合/顺序或任一字段（来源、正文等）不一致均判不可比（退出 1）。卡库为软链接、坏 JSON、深嵌套 JSON、超长整数、读取异常一律退出 2 且输出固定脱敏消息。

**口径区分**：卡库内容一致仅证明提案记录与该卡库文件相符，**不证明模型实际使用了卡片，也不证明性能**，此声明固定写入输出 `note`。

退出码：`0` 可配对；`1` 配对条件不满足（附原因）；`2` 输入异常（篡改、换行符改写、非法 UTF-8、坏 JSON、task 类型错误、symlink、重复 JSON 键、缺失字段、坏摘要、读取异常等），固定脱敏消息、**无 traceback、无路径**。输出仅含脱敏 JSON 摘要：可比性结论与原因、命中卡片 ID、源码是否变化，以及"元数据自述"与"可复核事实"的区分。**不输出路径、源码、提示词或卡片正文。**

## 可复核事实（本工具重算）

- `kernel.cpp` 的 SHA-256 与 `proposal.json` 记录一致（篡改检测）——**摘要按文件原始字节复算**，换行符改写（如 LF→CRLF）、非法 UTF-8、字节级任何改动都会被拒绝；
- `contract` 与注册表公开契约一致；
- `baseline_sha256` 与注册表基线源码重算摘要一致；
- 两侧 `task`、`contract`、`baseline_sha256`、`parent_sha256`、`model`、`feedback` 对对相等；
- 双方 `method` 均为 `codex` 且 `model` 为非空相同标识；
- 第一份不含 `knowledge` 字段；第二份含 `knowledge`，上下文 `soc`/`cann` 必须为非空字符串，命中卡片必须同时匹配 task、stage、soc、cann（缺失键或错误类型不计入），至少一条命中。

## 元数据自述（不做已验证声明）

`model`（模型自述标识，无法从本地重算）、`feedback`、`parent_sha256`（父源码文件未随案提供时仅做两侧一致性比较）、`knowledge.sha256`（**未提供原始卡库时不可宣称已验证其摘要**，输出中标注 self-reported, not verified）。`source_changed == true` 只表示源码文本不同，**不代表质量提升**。

## 测试

`tests/test_compare_proposals.py`：大部分用例使用自写提案 fixture（不经 `propose` 构造、不调用模型）；另含经 `propose` 构造的端到端与干跑用例（模型被 mock，不联网、不真实调用模型）。覆盖：可配对（源码变化/相同源码）、条件不满足（任务、方法、模型缺失/不同、feedback、契约、基线、父摘要、知识缺失/误放、卡片空、卡片不匹配、卡片环境错配）、异常输入（源码篡改、CRLF 改写、非法 UTF-8、坏 JSON、深嵌套、超长整数、symlink、重复 JSON 键、缺失字段、坏知识摘要、重复卡片 ID、目录不存在）、`--knowledge` 复核（摘要一致/篡改、无命中、来源/正文/顺序/额外字段/缺字段篡改、symlink 卡库、mock ask 端到端与干跑）、CLI 子进程与用例错误，以及输出脱敏断言（无路径、无源码、无卡片正文）。测试代码兼容 Python 3.8（不使用 `dict | dict`）。

运行：`PYTHONPATH=src python3 -m unittest discover -s tests -p test_compare_proposals.py`。

## M5 · RMSNorm 同预算对照的离线步骤（Issue #39）

两侧**仅知识开关不同**，其余输入全部固定：任务 `rmsnorm`、公开卡库 `examples/knowledge.json`、同一模型（`KM_MODEL` 显式设置并导出）、注册表基线、无反馈、每侧一次提案（单次预算）、互相独立的输出目录。

### 第一步（默认路径）：mock 干跑，完全离线

不调用真实模型：模型被 mock、卡库为仓库自有 `examples/knowledge.json`、提案经 `propose` 在临时目录构造，随时可运行：

```sh
PYTHONPATH=src python3 -m unittest -v \
  tests.test_compare_proposals.DryRunKnowledgeExample
```

该干跑断言：模型各调用一次；启用侧提示词等于禁用侧提示词加上恰好一段命中知识（防护行与两张命中卡正文）；`compare_proposals --knowledge` 对产出提案判定 `comparable=true` 且知识摘要 `verified`。

### 第二步（可选，需先获授权）：真实模型调用

前置条件：获准的环境已安装可用模型 CLI、并已明确允许向其发送公开源码与自有知识；`KM_MODEL` 已设置。**设备侧当前保持离线**（无模型 CLI、无外发授权），此步骤仅在主线核查并授权后于许可环境执行。

```sh
set -eu                      # 任一步失败立即停止；失败目录保留，不删除
export KM_MODEL="${KM_MODEL:?KM_MODEL must be set and exported}"
ROOT="$(mktemp -d)"          # 每轮全新根目录，避免重跑时审计到旧目录的 000001
# 禁用知识侧（独立目录）
KM_MODEL="$KM_MODEL" PYTHONPATH=src python3 -c 'from kernelmind.cli import main; main()' \
  propose rmsnorm "$ROOT/ab-disabled" --codex
# 启用知识侧（独立目录，四选项齐开）
KM_MODEL="$KM_MODEL" PYTHONPATH=src python3 -c 'from kernelmind.cli import main; main()' \
  propose rmsnorm "$ROOT/ab-enabled" --codex \
  --knowledge examples/knowledge.json --stage codegen \
  --soc Ascend910B4 --cann 8.5.0
# 离线配对审计并复核卡库（attempt 路径以本轮目录实际产物为准）
PYTHONPATH=src python3 tools/compare_proposals.py \
  --knowledge examples/knowledge.json \
  "$ROOT/ab-disabled/000001" "$ROOT/ab-enabled/000001"
```

任一步失败即停止并保留失败目录与错误输出，重跑使用新的 `mktemp -d` 根目录，不覆盖、不复用旧 attempt。

**分界约定**：
- **失败留存**：任一步失败不删除已产生的提案目录与错误输出，保留原始 `proposal.json` / `kernel.cpp` 供事后审计；`propose` 的去重基于存储结果，重复运行不覆盖。
- **严格核验（离线，本仓库范围）**：`compare_proposals.py` 的重算与配对检查、`--knowledge` 卡库复核、提示词差异仅为命中知识段的断言（见第一步干跑）。不联网、不编译、不执行。
- **人工源码审查**：提案保持 `status="unreviewed"`；两份 `kernel.cpp` 须由人工逐行审查后才可进入下一步，审计结果（含 `source_changed`）不构成质量或安全性结论。
- **真机验收**：仅在人工审查通过后，按仓库 NPU 验收流程编译与运行候选并交错计时；此前的所有离线步骤不接触设备。

## 首次真实配对 · [#41](https://github.com/18liumin/KernelMind/issues/41#issuecomment-8213824538)

基于 aff14d36，首次配置的模型被账号拒绝，未生成提案。另建目录，固定 gpt-6-astra、注册基线、无反馈，先 A 后 B，每侧一次。两份源码、公开契约、基线与原始示例卡库复核通过，B 命中分段与同步两条自有卡。模型标识来自调用配置。

|组别|源码 SHA-256 前八位|静态审查|
|---|---|---|
|A 禁用|bd36e015|32 block，逐行先按最大绝对值与 1 的较大者缩放，调整 epsilon 后归一化|
|B 启用|c6ef8b7a|4 block，直接平方，未做缩放|

两者均使用标量补偿求和，没有 WholeReduceSum。两者向量写入后均通过 PipeBarrier 再做标量读取，需在设备端核对同步要求。独立 NumPy 探针中，64 个 1e20 的 FP32 输入直接平方得到无穷大，FP64 参考输出约为 1。该探针只提示 B 的溢出风险，未执行候选。单次配对无法区分随机采样与知识影响。两份提案保留在本地，未经隔离验证，不可据此排名。
