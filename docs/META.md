# V1.0 受约束的 Harness 自进化

## 从空目录复现

在项目根目录安装 requirements.txt 的 NumPy，准备 C++17。以下均不调用模型。第一行通过搜索产生训练轨迹，第二行的 D 请使用第一条命令打印的实验目录。

```bash
python3 search.py reducesum --budget 6 --team rules
D=runs/search-reducesum-替换为实际后缀
python3 meta.py runs/registry --train "$D/state.json" --holdout silu softmax --budget 3
python3 search.py rmsnorm --policy runs/registry/active.json --budget 6 --jobs 1 --confirm
```

另起一轮时，--train 可以传多个不同的新 state.json。可把使用 active.json 获得的轨迹加入下一轮训练。硬件或代码版本变化时另建 registry。元评估继承训练后端，NPU 训练命令加 --backend ascend。部署策略时也指定同一后端。初次操作请先读 NPU_HANDOFF.md。

## 进化边界

- policy.derive 让每个训练任务的最快有效配置投票，扣除在数值失败中与优胜者不同的字段值。得到偏好的块数、行布局、累加模式和输入搬运策略。失败记录影响顾问介入频率。重复出现相同训练数据和父版本时跳过之前拒绝的周期，从 1、2、3 中尝试余项，耗尽就要求新证据。
- 使用该策略时基线仍然优先。之后按 period 周期，在未测且合法的调度中按字段距离选一项，其余名额由原有 UCB 搜索填充。为复现实验请使用 --jobs 1。版本只改变搜索调度，不生成任意 Python、不修改参考实现、容差、评分或模型参数。离线策略与 --team、--memory、--skill 分开运行以便归因。
- --budget 为每个算子每组候选数（2–7），不是总算力或 Token 预算。至少两种不同留出算子，禁止与本轮或活动祖先训练任务重合。每个任务两组使用相同 seed、随机复核输入、数据清单及编译并发，交错运行顺序。每组以 512 列最低时延者进入复测。两组选择相同配置视作持平。反复使用同一留出集有过拟合风险，发布前另用独立任务和真实输入。
- 只有各任务预算跑满、无基础设施错误、通过数不下降、至少一个任务选出不同方案，而且所有不同方案在四个宽度分别胜出至少 4/5 轮、加速比中位数至少 1.03 时，才会原子替换 active.json。未晋升是正常结果，检查 report.json 的 status 与 active.json，不以退出码判断加速。
- 每个 revision 记录训练快照、候选配置、运行日志、两组子目录和 report.json。中断若停在 running 不得当作成功，以 active.json 为准。单写者运行，不要并发更新同一注册表。晋升后可运行 python3 meta.py runs/registry --rollback 返回父版，base 不可再回滚。不要直接部署 revision 下未获批准的策略。

## 证据限制

五种单输出算子、FP32 连续二维输入，搜索空间很小。CPU 模拟不具备设备并行能力。实际测量与测试夹具分开保存。回滚和晋升的状态切换由自动化测试覆盖，具体实验结论查 demo10。没有把未通过的规则当作收益或通用硬件知识。
