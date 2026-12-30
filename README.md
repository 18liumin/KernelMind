# KernelMind v1.0

**接手 NPU 调试请先看 [交接手册](docs/NPU_HANDOFF.md)**。另见 [架构与实验协议](docs/DESIGN.md)、[本地验证记录](docs/VALIDATION.md)、[示例看板](demo/index.html)。

下方为 main 分支的 v1.0 用法。使用 NPU 新功能请先切换到 `refactor/kda-npu`。

## NPU 开发路线图

[实时里程碑](https://github.com/18liumin/KernelMind/milestones) · [开发分支](https://github.com/18liumin/KernelMind/tree/refactor/kda-npu) · [真机数据](https://github.com/18liumin/KernelMind/blob/refactor/kda-npu/docs/NPU_RESULTS.md) · [接手手册](https://github.com/18liumin/KernelMind/blob/refactor/kda-npu/docs/NEXT.md)

| 阶段 | 目标与验收条件 |
|---|---|
| [M1 · 评测与性能分析](https://github.com/18liumin/KernelMind/milestone/1) | 910B4 已完成五个 FP32 算子的精度验证。RMSNorm 支持计时前换输入、混合尺度检查和严格续跑，msprof 报告可离线复核。 |
| [M2 · 向量归约](https://github.com/18liumin/KernelMind/milestone/2) | [实验候选](https://github.com/18liumin/KernelMind/pull/30) 在固定四核下与 Kahan、plain 对照。先验证每个 64 元素段和同步，再进行四宽度交错计时。通过精度和性能验收后才考虑纳入搜索。 |
| [M3 · 隔离执行与源码修复](https://github.com/18liumin/KernelMind/milestone/3) | 先在 Linux Docker 验证隔离与清理，再测试编译失败修复、预算耗尽、隐藏测试脱敏和中断恢复。 |
| 后续方向 | 用独立算子和真实负载检验经验迁移，记录失败样本、达标所需次数和端到端收益。 |

性能数据以各实验注明的项目基线为准。CPU 模拟只用于功能回归。最新进展见各里程碑关联的 Issue 和 PR。

## V1.0 入口

- [元策略提案、对照、晋升和回滚](docs/META.md)
- [本次 CPU 对照结论](demo10/README.md)
- [跨算子技能](docs/SKILLS.md)
- [KDA 借鉴与外部负载格式](docs/KDA.md)

默认运行离线。最终验收请走 search.py。先运行 python3 doctor.py 和 python3 -m unittest -v。历史 demo、demo03、demo04、demo10 只作只读证据，不是可以续跑的完整构建目录。

## v0.3 决策与复测

[团队模式与参数](docs/TEAM.md) · [四种宽度的复测看板](demo03/index.html) · [复测原始数据](demo03/state.json)

```bash
python3 search.py reducesum --team rules --budget 8 --jobs 2 --confirm
```

默认本地规则。在线双角色需显式启用 --team codex。首轮排名与复测结论独立保存。

## 基础调度搜索

先按下文安装运行依赖。在项目根目录执行以下命令，无需登录模型。

```bash
python3 doctor.py
python3 search.py reducesum --budget 6 --jobs 2
```

第一行输出是本次实验目录，最后一行是可直接用浏览器打开的 index.html。用实际目录替换下方 D。不要同时对同一个目录续跑。

```bash
D=runs/search-reducesum-替换为实际后缀
python3 search.py reducesum --resume "$D" --budget 10
python3 search.py reducesum --replay "$D/best.json" --seed 123
python3 search.py reducesum --memory "$D/state.json" --budget 4
python3 search.py softmax --plan examples/softmax.json --budget 4
python3 dashboard.py "$D"
```

默认搜索预置计划。加 --codex 会先请求一次模型生成计划。模型规划失败直接退出。如需多轮模型纠错，先运行 km.py --agent codex，再把通过的 response.txt 交给 search.py --plan。未启用在线团队时搜索过程本身不调用模型。--resume、--replay、--plan、--codex 四选一。--output 改写新实验目录的父目录。只在本机可信实验上使用 --resume、--memory 和 execute()。

v0.2 同时保留以下 v0.1 单方案接口。两种报告格式有区别，execute() 读取 km.py 的 report.json，搜索方案由 search.py --replay 重建。

## 单方案生成与验收

单 Agent 算子原型。模型只提交 JSON 计算步骤，程序检查依赖、生成 Ascend C 源码、编译并用 NumPy float64 参考值验收。CPU 使用 shim.h 模拟部分 API，执行生成的 C++ 计算逻辑。它不模拟 NPU 并行、流水、缓存和性能。

## 在项目目录运行

需要 Python 3.8+、NumPy 和支持 C++17 的编译器。依赖缺失时运行 `python3 -m pip install -r requirements.txt`。

```sh
python3 km.py all
python3 -m unittest -v
KM_MODEL=gpt-6.1-sol python3 km.py softmax --agent codex --attempts 3
```

默认 offline 用预置计算步骤测试编译与评测链路。codex 模式调用已登录的 Codex CLI，使用只读临时会话，会消耗模型额度。KM_MODEL 可改为账号支持的模型，缺省使用 CLI 默认值。会发送算子公式、指令语法、前次方案与诊断摘要（可能包含编译路径）。模型调用失败直接报错，不切换到离线方案。

每次运行产生 runs/任务名-随机串/report.json。每轮子目录包含模型或预置方案 response.txt、生成文件 kernel.cpp、编译日志 build.log 和可执行程序。模型输出无效时只保存已产生的文件。任何任务失败退出码非零。

## 用自己的数据运行

将下面的路径替换为本机已通过的实验目录，只运行自己信任的二进制文件。

```python
import numpy as np
from execute import execute
x = np.ones((3, 64), dtype=np.float32)
z = execute("runs/softmax-_2o3ww9n", x)
print(z.sum(axis=1))
```

输入统一转为连续 FP32 二维数组，行数 1–1024，列数 64、128、256 或 512。add 需要同形状的第三个参数 y。silu 为逐元素激活。softmax、reducesum、rmsnorm 沿末轴计算。reducesum 内部广播，execute 返回 [rows,1]。rmsnorm 无权重，epsilon 为 1e-5。当前为单核逐行基线，归约采用标量循环，和式用补偿累加。

## 回放与昇腾预接入

```sh
python3 km.py softmax --replay runs/softmax-_2o3ww9n/1/response.txt --seed 123
# Linux NPU 主机加载 CANN 环境并设置 ASCEND_HOME_PATH、KM_SOC 后
python3 km.py softmax --backend ascend --replay runs/softmax-_2o3ww9n/1/response.txt
```

回放会用当前代码生成器重新编译。Ascend 分支使用 ascendc_library、ACL 和逻辑设备 KM_DEVICE（默认 0），尚待目标机核验 CANN 版本、构建路径、指令及同步行为。无环境会退出，不使用 CPU 替代。尚未实现 CANNBench 提交格式、硬件计数器分析和跨任务自进化。

## 验收边界

每个任务四种宽度，每种八行，含随机值、常数、零、近零、正负抵消和大幅值。要求所有输出有限且绝对误差不超过 atol + 2e-5 × |参考值|，ReduceSum 的 atol 为 3e-4，其余 1e-5。仅覆盖所列输入，不能保证任意极值、非有限值或其他形状正确。

## 五个模型方案批量复测

执行 `python3 check_examples.py` 从 examples 中读取保存的五个模型方案，使用当前生成器重新构建，不调用模型。结果汇总至命令打印的 summary.md。真机环境就绪后可执行 `python3 check_examples.py --backend ascend`。

V0.4 新增 [跨算子技能提炼和验证](docs/SKILLS.md)。
