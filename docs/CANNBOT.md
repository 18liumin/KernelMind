# CANNBot 本地适配器与 910B4 知识核验（M4 · Issue #31）

本文记录 CANNBot 上游核实结论、本地适配器 `tools/import_cannbot.py` 的使用约定，以及在 910B4 / CANN 8.5.0 真机上对两条 RMSNorm 知识的本机核验。适配器产出与 `docs/KNOWLEDGE.md` 的卡片 schema 完全一致；是否接入生成由主线决定，本工具不做任何自动接入。

## 1. 上游核实（2026-12-30，待官方交叉链接进一步证实）

**结论：存在公开候选上游；其"官方身份"与"已获具体用途授权"均未经官方交叉链接证实，标注待核实。本仓库未复制任何第三方正文，交付不依赖官方性结论。**

**公开候选仓库**（均为公开可访问、可固定 revision 的 GitHub 仓库）：

| 项 | 内容 |
|---|---|
| 组织 | [hicann (HiCANN)](https://github.com/hicann)——**公开候选，官方身份待核实**（组织无 bio/官网/官方交叉链接） |
| 主仓库 | [hicann/cannbot](https://github.com/hicann/cannbot)，固定 revision `d970a618b8b0`（master，2026-12-29） |
| Skills 仓库 | [hicann/cannbot-skills](https://github.com/hicann/cannbot-skills)，固定 revision `987e3d96b46f`（master） |
| DSL 仓库 | [hicann/cannbot-dsl](https://github.com/hicann/cannbot-dsl)，固定 revision `7b0d640508c2`（master） |

**许可（公开事实，可独立核查）**：三仓库 LICENSE 文件均为 *CANN Open Software License Agreement Version 2.0* 的原文（华为 CANN 开源许可；GitHub SPDX 显示 NOASSERTION 仅因该许可非标准 SPDX）。该许可第 2、3 条为公开条款：授予有限、免版税、不可再许可、可撤销的许可，限为"在华为 AI 处理器和/或本软件的系统中使用"而下载、使用、修改、集成和分发；不得移除版权声明；分发须随附许可副本。

**待核实项（如实标注）**：
- hicann 组织与华为的官方关系仅有间接依据（组织名 HiCANN、仓库内容为 CANN/AscendC 等华为专有名称、许可协议主体为"you and Huawei"），**无 hiascend.com 等官方渠道的交叉链接佐证**；
- KernelMind 引用上游技能正文是否落入许可授权范围属许可条款解读，**设备侧不做"已获授权"的断言**，留给主线评估。

基于以上不确定性，本仓库只交付转换器与自写 fixture，**不包含任何上游正文**；待官方性与授权评估完成后再决定是否引入快照正文。

**Skills 布局（固定 revision `987e3d96b46f` 下经 git trees API 核实）**：`cannbot-skills` 按领域分包：`communication/`、`graph/`、`infra/`、`model/`、`ops/` 等，每个技能为 `<domain>/<skill-name>/`，含 `SKILL.md` 与可选 `references/`、`evals/`、`assets/`，共 9415 个路径、60+ 个 `SKILL.md`。

## 2. 适配器使用

```sh
python tools/import_cannbot.py SNAPSHOT MAPPING OUTPUT
```

- `SNAPSHOT`：`cannbot-skills` 某 revision 的只读本地快照目录（获取方式由人工审核决定，工具不联网、不执行上游代码）。快照根目录本身不得为 symlink；拒绝后统一 `resolve` 再比较，因此快照的祖先路径含别名（如 macOS 临时目录）不影响正常导入。
- `MAPPING`：人工审核过的 JSON 映射，键为 `soc`（必须 `Ascend910B4`）、`cann`（必须 `8.5.0`）、`entries`（最多 128 项）。每项键为 `id`、`task`、`stage`、`source`、`file`、`sha256`、`start_line`、`end_line`。任意层级的重复 JSON 键均拒绝。
- `OUTPUT`：输出的知识卡片 JSON（UTF-8 数组），每项仅 `id`/`task`/`stage`/`soc`/`cann`/`source`/`text` 七个字符串字段，与 `docs/KNOWLEDGE.md` 表格逐条一致；`text` 取自快照文件 `[start_line, end_line]` 行（去首尾空白，≤600 字符，不得含 NUL）；`soc`/`cann` 由工具固定盖章。

拒绝规则（固定错误信息，退出码 1，不产生输出文件）：
- 路径：绝对路径、`..` 穿越、空段、越出快照（resolve 后比较）、任一快照内组件为 symlink、非普通文件、快照根为 symlink；
- 完整性：`sha256` 非小写 64 位十六进制、与文件字节不匹配（漂移）、文件非 UTF-8、行范围越界或非整数（布尔/浮点/字符串亦拒）、`text` 为空或含 NUL 或超 600 字符；
- 结构：mapping 键不齐或重复 JSON 键、`entries` 超 128 或非列表、entry 键不齐、id 非字符串/重复/非法（1–64 ASCII 字母数字 `._-`）、task 未注册、stage 不在 design/codegen/optimize、source 非 https/含凭据或查询参数/超 300 字符、soc/cann 与固定值不符；
- 输出（独占新建，绝不覆盖任何已有数据）：目标已存在（含硬链接——无论指向快照文件还是 mapping）、symlink、与 mapping 同一文件、位于快照内；序列化后（含末尾换行）超 256 KiB。

不联网、不执行快照内任何代码；输出文件不会自动接入任何生成路径。

## 3. 910B4 两条知识核验（本机 CANN 8.5.0，仅头文件、未运行 kernel、未调用模型）

设备：Atlas 910B4，逻辑卡 0，本机安装 CANN 8.5.0（aarch64）。以下为脱敏命令与命中结果（`<CANN>` 为本机 CANN 安装根，头文件属同一 CANN 许可范围，作为证据引用行号不复制正文）。

**知识 1：FP32 WholeReduceSum 向量归约每 repeat 处理 64 项，源重复步长为 8 个 32 字节块**——命中：

```sh
grep -n "ELEM_PER_REP_FP32\|ELEM_PER_BLK_FP32\|MAX_REP_NUM" \
  <CANN>/opp/.../ascendc/norm_common/reduce_common.h
# 27: constexpr uint32_t MAX_REP_NUM = 255;
# 28: constexpr uint32_t ELEM_PER_REP_FP32 = 64;
# 29: constexpr uint32_t ELEM_PER_BLK_FP32 = 8;
```

`ELEM_PER_REP_FP32 = 64` 直接印证每 repeat 64 项；dav_c220 实现（`<CANN>/asc/impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h`）中 `vcadd` 按 repeat 归约，与 [PR #30](https://github.com/18liumin/KernelMind/pull/30) 实测一致（`srcRepStride=8` 即 8×32B=64 项，由 KernelMind 实验 5/5 全胜的真机数据佐证，非本节头文件直接给出）。

**知识 2：WholeReduceSum（vcadd）后需 V→S 事件同步，标量 GetValue 前须 set_flag/wait_flag**——命中：

```sh
sed -n '160,180p' <CANN>/opp/.../ascendc/norm_common/reduce_common.h
# 173: event_t event_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
# 174: set_flag(PIPE_V, PIPE_S, event_v_s);
# 175: wait_flag(PIPE_V, PIPE_S, event_v_s);
# 177: return src_local.GetValue(0);   # 紧随同步之后
```

即 CANN 内置 norm 实现在 vcadd（PIPE_V 退役）与标量 `GetValue` 之间插入 `V_S` 事件同步，与 `examples/knowledge.json` 中 `km.rmsnorm.vector.sync` 卡片表述一致；CPU 模拟（shim stub）无法验证该流水线语义，已在卡片中如实声明。

**未命中/负例如实记录**：
- 头文件中无 "RMSNorm" 字面名——归约与同步均为通用原语，不以算子名出现（预期内，非缺陷）；
- `MAX_REP_NUM = 255` 给出 repeatTime 上界，配合宽度 64–512 得 repeat 1–8，未触及上界；
- 负例回归由 `tests/test_import_cannbot.py` 覆盖（见下节）。

**证据归属**：本节全部为本机 CANN 8.5.0 头文件证据 + KernelMind 自有实验记录；未使用 CANNBot 上游正文，两条知识与上游 Skills 内容是否一致**未经对照**（如需对照须先按第 1 节完成官方性与授权评估后再读快照）。

## 4. 测试

`tests/test_import_cannbot.py`：全部自写 fixture（无第三方正文），覆盖：正常导入（固定环境盖章、多 stage、空 mapping、祖先别名快照照常导入）、mapping 拒绝（重复 JSON 键含 entry 内、键不齐、环境不符、id 类型/字符集、task/stage 类型与取值、file 类型错误、映射坏 JSON）、source 拒绝（非 https、凭据、查询、超长、类型错误）、快照文件拒绝（摘要漂移与类型、行界与类型（布尔/浮点/字符串）、UTF-8、symlink 文件/目录、三类路径逃逸、快照根 symlink、空 text、NUL 摘录、600 字符上限）、输出拒绝（已存在路径不覆盖、硬链接指向快照文件/mapping 后原文不变、输出等于 mapping、输出 symlink、超限输出不留文件、输出入快照内）、上限（>128 项、快照缺失）、`kernelmind.knowledge.select` 集成回归（命中 2 卡、版本 miss 空、stage miss 空）、CLI 真实子进程（往返成功 + 二次运行拒绝覆盖且原文保持）。

运行方式：`PYTHONPATH=src python3 -m unittest discover -s tests -p test_import_cannbot.py`（在仓库根目录；依赖 `src/kernelmind`，`test_*` 需与 `tools/`、`src/` 同级）。
