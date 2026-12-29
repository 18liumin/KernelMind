# 实验决策与复测

在项目根目录使用 Python 3.8+、NumPy、C++17。默认不访问网络。

```bash
kernelmind run reducesum --team rules --budget 8 --jobs 2 --confirm
# 用第一行输出替换 D
D=runs/search-reducesum-替换为实际后缀
kernelmind run reducesum --team rules --resume "$D" --budget 12 --confirm
kernelmind dashboard "$D"
```

## 谁做决定

- 不提供 --team 时保留原有搜索。--team rules 启用本地性能分析和规则提案，无模型调用。--team codex 启用两个独立 Codex CLI 会话，架构角色先提案，审查角色收到提案后可改选。两者使用同一个 KM_MODEL 设置。另加 --codex 才会让模型生成初始计算计划。
- 有成功候选后，每批最多给顾问一个名额。历史优先项先行，其余名额仍由 evolution.select 决定。--jobs 1 时顾问可能占满后续批次，建议设为 2。--team codex 每次提案调用两次模型，预算 B 最多 2×(B−1) 次，另计初始生成。会发送算子计划、调度、性能摘要、失败编号和原提案，避免在敏感数据上启用。无网络、非法 JSON、越界索引会中断，不会自动降级。恢复时必须重复相同 --team，读取原 seed、repeats 和 profile。不要多人写同一目录。
- advisors.diagnose 记录最快方案七批耗时的中位数和相对中位绝对偏差 MAD%，列出精度失败。无硬件数据仅标记 timing_only。nominate 以最短字段变化为优先，按瓶颈提示排序，取最多五个未测方案。若某归约模式出现数值错误，优先测试其他归约模式。该规则是探索启发式，不证明归约导致错误。顾问只能返回候选编号及理由，不能改评测器。decision 字段保存输入快照、提案、选择和改动字段。
- rules 不依赖模型。codex 的控制流和边界仅用模拟响应测试，未验证在线质量；后续可用 kernelmind run softmax --team codex --budget 3 --jobs 2 做小规模联调。

## 可选硬件输入

仅支持新建 Ascend 团队实验时传 --profile。当前接收下面格式的归一化 JSON，尚无直接 msprof 导入。先运行同一算子、同一计划、同一 SoC 的单核基线，采集 8×512 FP32。明确注明报告、计数器及峰值口径。不要将占用率当作吞吐利用率。没有可比数据时省略参数。下面为虚构格式样例，禁止作为真机证据。

```json
{"task":"reducesum","plan":[["sum","x"]],"shape":[8,512],"soc":"示例芯片",
 "schedule":{"blocks":1,"layout":"stride","reduction":"kahan","skip_y":false},
 "source":"示例报告及归一化方法","bandwidth_pct":82,"compute_pct":31}
```

百分比在 0–100 内。当一项至少 75 且高于另一项至少 20 个百分点时标记相应方向，否则标记 mixed。访存提示优先试 skip_y，计算提示优先试块数。只提供先验，不能替代对每个候选的重新采集。来源和设备真实性由操作人员核实。完整数据写入 state.json，分享前检查路径与敏感信息。

## 如何判读结果

--confirm 在搜索结束后比较合格基线与最快非基线候选，即使基线首轮最快也执行。需至少两者通过，否则报错。每个宽度分别交替执行 AB、BA、AB、BA、AB，每次取七批耗时的中位数，五组比值均为基线除以候选。每个宽度要求中位比值至少 1.03 且至少胜四组，四个宽度都满足才将 confirmation.accepted 设为 true。该阈值属于工程筛选，不代表统计显著性。复测额外启动 40 个进程，不占候选预算。CPU 为串行模拟，Ascend 为含主机同步的时延。

state.json 的 confirmation.widths 含原始配对和次序。best.json 始终表示 512 首轮最低时延，不能直接当作确认通过。复测不通过不改变搜索程序的成功退出码。自动化应显式检查 confirmation.accepted。新增候选会清除旧复测，续跑需再次提供 --confirm。旧版本代码指纹不兼容，跨版本用 --replay 验证单个方案，重新搜索时用 --plan 加载计算步骤。

## 用 KDA 工作区连续搜索

先按 [工作区准备](BRIDGE.md#让-agent-从-kda-工作区开始)安装完整 KDA 与 Ascend C 补丁。使用 Python 3.13，控制端和评测端共用解释器。以下示例从项目根目录执行，无需提前创建工作区。

```bash
export PYTHONPATH="$PWD/src:$PWD/.upstream/ascend-kda/src"
python -m kernelmind loop add runs/add-loop --cpu --budget 2 --jobs 2
python -m kernelmind loop add runs/add-loop --cpu --budget 3 --resume
```

第一条实验命令把候选分成两组，并行提出两个方案。第二条只增加一个候选。预算是累计评测数，最多走完去重后的调度空间。每次评测创建独立的 KDA Git 工作区，串行申请同一逻辑卡，重新编译基线与候选。每轮都保留源码和原始评测数据，长跑前检查磁盘空间。

**提案方式**　默认 offline，从已通过精度测试、最差宽度加速比最高的方案附近选择未试过的调度。可调整分核数、行分配、归约方法和冗余输入搬运。显式传 --agent codex 会调用已登录的 Codex CLI，可能产生费用。每个提案开启独立临时会话，传入任务契约、候选菜单、基线瓶颈分类和最近八条结果摘要。模型仅返回编号，源码由本地生成。--jobs 范围为 1 到 8，只并行提案。该流程未启动上游 cellctl，也不自动执行模型编写的任意源码。

**恢复与诊断**　loop.json 的 pending 保存待评测编号，history 保存已完成项。候选编译或精度失败会被记录，下一轮继续。基线失败、模型返回非法编号或评测中断时先查看终端和对应 candidate 目录，排除问题后用原命令加 --resume。中断的候选会在新目录重跑。保持任务、代码版本、后端、设备、模型和负载一致。更换实验条件时新建目录。不要并发写同一实验。

**判读结果**　退出码 0 表示至少一个候选完成正确性检查和计时。只有宽度 64、128、256、512 各自五轮复测至少赢四轮、加速比中位数均达到 1.03，候选才有资格成为 winner。按四个中位数的最小值排名。winner 为 null 表示没有确认加速。按 history 中对应的 directory 查找 cell/repo/solution/kernel.cpp 和 submit-*/submission.json。CPU 结果仅用于流程验证。

**切换到真机**　先完成 [真机预检](NPU_HANDOFF.md)，设置单个 KM_DEVICE，去掉 --cpu，使用新目录。loop 自带租约，不要外套 npu-run。可用 --profile 传入上文的归一化基线 JSON，续跑时重复提供。带宽受限时离线提案优先考虑省略无用输入搬运。仅把瓶颈分类传给模型，不传报告路径或私有用例。尚未自动调用 msprof。工作区和评测器在同一账户下运行，不提供安全沙箱。
