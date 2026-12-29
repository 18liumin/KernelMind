# 首次真机验收记录（910B4）

## 环境

- 主机：l00683357debug10（容器，aarch64，openEuler 22.03 SP4，内核 5.10.0-216.0.0.115.oe2203sp4）
- NPU：Atlas 910B4-1（npu-smi 25.0.rc1.1），逻辑设备 0
- CANN：cann-8.5.0（ASCEND_HOME_PATH=/usr/local/Ascend/cann-8.5.0）
- Python 3.11.6 · CMake 3.27.9 · GCC 12.3.1
- KM_SOC=Ascend910B4 · KM_DEVICE=0 · KM_ASCENDC_CMAKE=\<CANN\>/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake（doctor 默认搜索路径在该版本 CANN 不存在，需显式指定）
- 代码：github.com/18liumin/KernelMind @ refactor/kda-npu（首验提交 1e86301）

## 首个错误与根因

1. **merge_mix_obj.sh 静默失败（无任何输出，make Error 1）**：CANN legacy function.cmake 将 ${CMAKE_BUILD_TYPE} 直接拼入 `--build-type`；为空时脚本解析 `shift 2` 失败，在 set -e 下立即退出。修复：configure 时显式 `-DCMAKE_BUILD_TYPE=Release`。
2. **run_kernel 找不到 libkm_kernel.so（rc=127）**：库生成在 build/lib/，宿主可执行在宿主子工程中构建，不继承模板 RPATH。修复：构架完成后把 build/lib 注入 LD_LIBRARY_PATH。
3. **rmsnorm 编译失败**：`Duplicate(v, s/float(n), n)` 触发“cast between floating and unsigned integer variable is not allowed in aicore function”（n 为 uint32_t）。修复：改为 `float(int(n))`（n≤512 无溢出）。

## 改动文件

- src/kernelmind/backends/build.py：cmake configure 增加 `-DCMAKE_BUILD_TYPE=Release`；ASCEND 构建后注入 LD_LIBRARY_PATH。
- src/kernelmind/backends/ascend/codegen.py：mean 归一化 `/float(n)` → `/float(int(n))`。
- runtimes/ascend/CMakeLists.txt：尝试性加入 CMAKE_BUILD_RPATH（实际 RPATH 由宿主子工程决定，该改动对修复非必需，保留无害）。

## CPU 回归

`python3 -m unittest discover -s tests`：Ran 38 tests — OK（skipped=6，按该版本测试定义，6 项为可选 KDA 集成测试）。修复前后一致。

## NPU 五算子精度（seed 828）

|算子|通过宽度|最大绝对误差|
|---|---:|---:|
|add|4/4|3.81e-06|
|reducesum|4/4|2.15e-04|
|rmsnorm|4/4|1.45e-07|
|silu|4/4|1.15e-06|
|softmax|4/4|4.05e-08|

证据：runs/examples-kakgy88p/summary.md 及各子目录 report.json（runs/npu-smoke-z5UdWkF4/examples.log 末行指向）。

## 多核与回放（ReduceSum 搜索）

- 候选含 blocks=4 多核方案并通过精度验收（schedule: {blocks:4, layout:stride, reduction:kahan}）。
- 首验记录数值为基线 105.43、最优 38.52、换 seed 123 回放 37.14。原记录标为 ms，runner.cpp 的 KM_US 和 state.json 的 us 实际以微秒记录。仓库未附原始样本，暂不认定这些数值的单位或加速比。
- 回放 4 宽度 + 多行数 cases 全部 failures=0（max_abs ≤ 9.98e-05）。
- 冒烟脚本内置校验（基线通过 + 多核方案通过 + 换 seed 回放）满足，输出“Smoke passed”。

## 集成复核（本地代码审查，待设备重跑）

首验修复提交为 5c2475a。其构建函数把新库目录插到全局 LD_LIBRARY_PATH 首位。连续构建后再跑基线时，动态链接器可能解析到另一个候选的同名库。这是风险，尚无证据证明首验发生了串用。集成版本改为每次启动前单独传递运行环境，缺少本次库时停止。下一次按 [真机手册](NPU_HANDOFF.md) 核对 timing.json，再执行交错复测。首验记录不覆盖这次改动。

## 未解决项

- 七批复测的原始 samples 未在本记录中展开，详见 search/replay 实验目录的 state.json 与 index.html。
- 计时为宿主机同步墙钟，正式优化需用平台事件/profiler 对照（与手册一致）。
- tools/ascendc.patch 针对 KDA 上游语言注册，与本次构建修复无关。

## 7bae52d 设备端复测反馈（待补证）

[设备端报告](https://github.com/18liumin/KernelMind/issues/1#issuecomment-8185124887)称五算子各四个宽度、四核 ReduceSum 和 seed 123 回放通过，冒烟脚本退出码为 0。报告确认主机同步计时以 µs/launch 记录。尚未取得完整 timing.json，最优方案只列出六个样本，回放只列一个。搜索显式用 10 次重复，回放默认 30 次，分别核验。暂不发布加速结论。

[补证请求](https://github.com/18liumin/KernelMind/issues/1#issuecomment-8185245712)还涉及测试发现数量与跳过原因，以及取消 KM_ASCENDC_CMAKE 覆盖后的自动发现。设备事件计时仍待验证。
