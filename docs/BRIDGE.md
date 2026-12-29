# 用 KDA 执行一次 KernelMind 提交

目标是复用 KDA 的异步执行接口，保留 KernelMind 的任务、编译器和判分逻辑。两条入口共享同一套设备锁。直接运行命令用 npu-run，接收上游请求用 AscendExecutor。两者不要嵌套，否则会等待自己持有的卡。

## 先确认本地租约

在项目根目录按 [安装说明](../README.md) 安装后执行。

```bash
npu-run --cpu --devices 0 --report runs/lease.json -- \
  python -m kernelmind submit add examples/source-add/kernel.cpp --backend cpu
```

报告只记录进程状态、卡号和耗时。精度与复测结论看 submit 输出的实验目录。退出码 75 表示租约等待超时，124 表示执行超时，130 表示调度器收到中断。子进程也可能返回相同数字，以报告的 status 为准。默认等待 60 秒、运行 900 秒，可用 --wait 和 --timeout 分别调整。

## 用完整上游源码验证接口

本机验证使用 Python 3.13 和 NumPy。先按 README 安装 KernelMind，再在同一虚拟环境执行以下命令。首次下载需要网络。

```bash
git init -q .upstream/kda
git -C .upstream/kda fetch --depth=1 https://github.com/NVlabs/kda.git 0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce
git -C .upstream/kda checkout --detach FETCH_HEAD
export PYTHONPATH="$PWD/.upstream/kda/src:$PWD/src"
python -m unittest discover -s tests -p test_kda_integration.py -v
python tools/kda_submit.py add examples/source-add/kernel.cpp --cpu --confirm
```

若 CANN 使用独立环境，传入 --python /绝对路径/到/worker/bin/python。执行端也要安装 KernelMind 和 NumPy。上游主程序没有启动，脚本直接构造 ExecRequest，经 build_command 调用本地 submit。最后一行 JSON 是 ExecResult 摘要。退出码 0 表示提交合格，仍须查看 confirmed 才能判断加速。

本机 Python 3.11 导入完整上游包时遇到 dataclass 默认值错误。只测试接口时可改用以下方式，提取固定版本的两个原始模块和许可证，使用空包初始化文件。离线时加 --checkout /path/to/kda 指向含上述提交的仓库。目标目录只需生成一次。

```bash
python tools/kda_protocol.py
export PYTHONPATH="$PWD/.upstream/kda-protocol/src:$PWD/src"
python -m unittest discover -s tests -v
```

## 真机交接

完成 [环境预检](NPU_HANDOFF.md)，确认所有进程的逻辑卡映射一致，且已获授权使用对应卡。以下命令要求已设置 KM_DEVICE 并加载上面的上游接口。

```bash
npu-run --devices "${KM_DEVICE:?}" --timeout 3600 --report runs/smoke-lease.json -- bash tools/npu_smoke.sh
python tools/kda_submit.py add examples/source-add/kernel.cpp --devices "$KM_DEVICE" --confirm
```

两条命令默认要求 Ascend 环境，预检失败就停止。npu-run 只设置 KM_DEVICE，若直接调用 submit 需显式指定 --backend ascend。保留日志和报告，在同一张卡上对比直接提交与桥接提交的精度。再把示例复制到临时目录，将 Add 改成 Sub，预期基线通过、候选在 verify 阶段失败。

## 使用边界

- 仅运行可信代码。子进程继承筛选过的工具链环境，仍可访问宿主机文件与网络。缺少 CANN 环境变量时先对照 worker.py 的传递列表。
- 每个请求租用一张卡。卡池按 --devices、KM_DEVICES、KM_DEVICE、0 的顺序选择。POSIX 文件锁只协调同机共享锁目录和卡号映射的进程，默认目录为 ~/.cache/kernelmind/locks，可设置 KM_LOCK_DIR。直接调用 submit 会绕过租约。
- native 后端暂不支持挂载、数据集、资源目录、锁频和单请求多卡。runtime_identity 返回 None。尚未接入上游 launcher、独立评测容器或 NPU 设备事件计时。
