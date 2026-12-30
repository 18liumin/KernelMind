# M4 · 给 Ascend C 源码提案提供知识

第一版按标签精确匹配。示例来自 KernelMind 的 [M2 实验](https://github.com/18liumin/KernelMind/pull/30)，与 CANNBot 上游独立。[设备侧适配任务](https://github.com/18liumin/KernelMind/issues/31)负责核实上游、许可与版本。当前不会自动下载外部资料。

## 先离线预览

在源码根目录运行以下命令，无需设备或模型。

```sh
kernelmind knowledge rmsnorm --knowledge examples/knowledge.json \
  --stage codegen --soc Ascend910B4 --cann 8.5.0
```

应命中分段和同步两条卡片。把版本改为 8.5.1，预期 cards 为空。环境由调用方显式指定，程序不会自动判断实际硬件。

## 可选的模型调用

先人工审核卡片、公开来源、使用许可和可外发范围。下面的命令会把命中正文随任务契约和代码发给 Codex。仅在允许外发时运行。

```sh
kernelmind propose rmsnorm runs/notes-demo --codex \
  --knowledge examples/knowledge.json --stage codegen --soc Ascend910B4 --cann 8.5.0
```

模型只收到命中卡片的正文。按文件顺序最多选前三条，每条最多 600 个字符。未命中时在调用模型前中止。去掉全部四个知识选项即可恢复原流程。离线生成和回放不注入知识。源码保持 unreviewed，不能直接运行。

在每个提案的 proposal.json 中检查 knowledge 字段，可见文件 SHA-256、环境及命中内容和来源。文件发生变化会保留独立记录，即使模型输出相同。摘要用于对照版本，不能证明内容可信。提示词中的数据标记也不能保证模型忽略恶意指令。

## 适配器约定

参照 [JSON 样例](../examples/knowledge.json)。UTF-8 数组最多 128 项、256 KiB。每项仅含以下七个非空字符串。

|字段|要求|
|---|---|
|id|唯一，1–64 个 ASCII 字母、数字、点、下划线或连字符|
|task|已注册任务名|
|stage|design、codegen 或 optimize，由调用方选定|
|soc、cann|精确匹配目标芯片和版本|
|source|公开 HTTPS 定位链接，最多 300 字符，无凭据或查询参数，人工核对固定版本|
|text|已审阅的简短知识，最多 600 字符|

接入验收时，设备 Agent 提交脱敏的命中、未命中和负例结果。主线复核来源与适用范围，并以相同任务和预算比较有无知识的提案。命中率、编译通过率、精度和性能分开记录。M2 加速数据只衡量向量实现，不能归因为知识注入。
