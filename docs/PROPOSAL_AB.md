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

`tests/test_compare_proposals.py`：全部自写提案 fixture（不经 propose、不 mock 模型也不调用模型），覆盖：可配对（源码变化/相同源码）、条件不满足（任务、方法、模型缺失/不同、feedback、契约、基线、父摘要、知识缺失/误放、卡片空、卡片不匹配）、异常输入（源码篡改、symlink、重复 JSON 键、缺失字段、坏知识摘要、重复卡片 ID、目录不存在）、CLI 子进程与用例错误，以及输出脱敏断言（无路径、无源码、无卡片正文）。

运行：`PYTHONPATH=src python3 -m unittest discover -s tests -p test_compare_proposals.py`。
