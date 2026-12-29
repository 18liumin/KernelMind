# 架构与实验协议

## 一次实验的路径

1. tasks.py 加载各目录中的独立契约，agents/plans.py 校验单赋值指令。操作数为 x、双输入任务的 y 或严格小于当前指令号的整数。下标从 0 开始，结果取最后一项。限制 1–12 条，二元 add/sub/mul/div，一元 neg/exp/sqrt/plus1/eps/max/sum/mean。eps 加 1e-5，归约在行内广播。模型不直接写评测器。
2. codegen.py 的 generate(task,plan,**schedule) 校验参数后生成 kernel.cpp。每个中间值占一行 FP32，片上申请 (指令数 + 2) × n × 4 字节。skip_y 省略第二路搬运，仍分配空间。每个逻辑核处理不同的行，stride 轮流取行，range 按比例连续分段。单核两种布局等价，只保留 stride。
3. backends/build.py 将 runner.cpp、shim.h 和 CMakeLists.txt 复制到独立目录。CPU 通过 KM_CPU 走 shim，虚拟核按序执行。Ascend 使用 CMake 构建共享库和主机程序。设备实际支持取决于目标机。构建限时每条命令 240 秒。
4. run_kernel rows n [repeats] 从 stdin 读连续本机字节序 FP32。普通执行读 x/y 两块、写一块，带正数 repeats 时读两组 x/y、写两块输出。每块 rows × n × 4 字节。单输入任务也传 y。ReduceSum 每行同值，实际公开接口 execute() 只取第一列。计时记录写 stderr。常见退出码 1 参数、2 输入、3 ACL、4 输出。验证进程限时 60 秒，性能进程 120 秒。
5. judge/verify.py 使用 NumPy float64 参考和 task.toml 中的逐元素容差。judge/evaluator.py 中的 evaluate 先跑常规集，再用 seed+1 和 1/3/7/5 行复测不同宽度，覆盖核数大于行数和不整除。第二组也是筛选条件，不能作为独立泛化成绩。
6. judge/evaluator.py 中的 measure 使用 8×512，预热一次后跑七批，每批 --repeats 次（默认 30）。取每批单次平均微秒数的中位数，复核末次输出。CPU 包含模拟缓冲区分配，NPU 包含主机 launch 和逐次同步，均不含进程启动和主机设备拷贝。没有测带宽、硬件利用率或官方分数。

## 进化搜索

搜索单位是同一份计算计划下的调度参数。块数 1/2/4/8，布局 stride/range，求和 kahan/plain，单输入可省略 y。空间大小为 Add 7、SiLU 14、其余 28。每个组合仅测一次。plain 是故意保留的比较路径，可能因浮点误差被淘汰。

起点为单核 stride、补偿累加、保留 y。合格候选按延迟取前五。mutation 改一个字段，crossover 逐字段继承两个父代并排除原样复制，rewrite 从剩余空间重新抽样。这里的 rewrite 只重选调度，不改算法。无合格父代时仍可随机探索。

evolution.select 对可用操作按 UCB1 选择。成功奖励为当前最低延迟除以候选延迟，失败为零。未尝试操作优先，其他操作得分为平均奖励加 sqrt(2 ln(2+总次数)/操作次数)。批内待测项先计次数，不计收益。随机种子和候选排列可重复，实际耗时波动会改变后续父代。

--jobs 1..8（默认 2）控制一个批次内的候选生成数量和编译并发。编译全部结束后串行验证与计时。--budget 是包括失败在内的累计上限，空间耗尽或整批构建失败会提前结束。退出成功仅说明目录有合格候选，验收需检查各阶段。--replay 单独重测一个方案。

## 持久化和故障恢复

- state.json 保存 task、plan、seed、repeats、backend、env、rows。每批完成后原子替换。rows 记录 id、action、parents、schedule、stage、cases、error 或 samples 与 us。编号从 1 开始。
- 每个数字目录保存源码、构建依赖、build.log、可执行文件和 trial.json。best.json 是当前最低延迟候选，含 task、plan、schedule。index.html 是离线看板，父代可跳转。dashboard.py 可从 state.json 重建页面。
- 续跑必须显式提供相同 task 和 backend，保留原 seed 和 repeats。代码或环境指纹变化会拒绝续跑。未提交批次会重建，不要并发写同一目录。跨机器或换版本请仅回放 JSON。指纹没有覆盖驱动、编译器实际版本和所有设备属性。
- --memory 接受相同任务、计划和环境的 state.json。优先复测旧冠军，跳过曾发生数值失配的具体配置，忽略设备或编译失败。不同种子的误差可能不同，需要重新探索时去掉该参数。跨算子实验使用[独立技能流程](SKILLS.md)。

## 开发扩展

同协议任务仅需[添加任务目录](TASKS.md)，并测试对应输入。新增指令需更新 validate、模型提示词、generate 和 shim 实现。新增硬件优先抽离 build、执行协议和计时方式，保持 reference 独立。不要以自测输出替代参考值。优先补充 NPU 专用事件计时、多轮交错复测和跨版本设备指纹，再接入官方任务包。

关于顾问选择和配对验证见 [团队协议](TEAM.md)。
