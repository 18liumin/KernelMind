# 跨算子技能

在项目根目录，从同一版本、同一环境的新搜索开始。例子不使用大模型。

```bash
kernelmind run reducesum --team rules --budget 8
# 将 D 设置为上条命令首行目录
kernelmind skills "$D/state.json" rmsnorm --limit 2
# 将 S 设置为 kernelmind skills 首行目录，仅使用 index.json 中 validated 的编号
kernelmind run rmsnorm --skill "$S/1/skill.json" --budget 6 --team rules
```

源与目标必须不同。只比较恰好改变一个字段的调度。若一方精度失败、另一方通过，提炼精度假设；若两方通过且慢快比至少 1.03，提炼速度假设。构建错误不作为数值证据。按精度优先和来源顺序，最多检验 limit 个。没有匹配假设时返回错误，换有相同调度字段的目标或增加源搜索预算。

目标使用预置计划及新 seed（源 + 1000），独立编译对照和候选，沿用全套双组验收。精度技能要求对照再次出现逐元素数值失配且候选通过；速度技能要求四种宽度分别复测通过。每次生成独立版本目录，source.json 保存来源，index.json 列状态，数字目录存 SKILL.md、skill.json、两个试验和复测记录。rejected 是科学结论，不是程序失败。CLI 不自动发布任何未验证规则。

--skill 从可信卡片中读取目标调度并置于基线后作为优先候选，仍要重新编译验证。若候选本身就是基线则不会重复生成。仅适用卡片所记任务、计划及环境。环境指纹不是签名，不能确保所有驱动版本一致。版本切换后应重建证据。NPU 使用源搜索参数 --backend ascend，kernelmind skills 自动继承后端和设备环境。禁止用 CPU 结果替代设备证据。
