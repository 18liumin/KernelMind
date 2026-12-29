# CPU 容器正确性预检

这是 v1.5 任务 B 的实验入口。目标是让受信任的控制端检查 [源码提案](TASKS.md#生成待审阅源码) 的计算结果。没有 Docker 时拒绝执行。当前不接入自动搜索，不授予设备访问权，不接受候选自报的计时或分数。容器实测通过前，仅用已审核的示例验收。

## 在隔离的测试主机上复现

使用本机 Linux Docker 引擎，确认 docker context 指向本机。预先准备经过审核、不声明额外挂载卷的本地 Linux 镜像，含 g++、C++17 标准库、/bin/sleep 和 /bin/sh。下面的镜像名替换为本地已有名称。命令不会主动拉取镜像。

```bash
export KM_TEST_DOCKER_IMAGE="$(docker image inspect --format '{{.Id}}' YOUR_LOCAL_IMAGE)"
python -m unittest discover -s tests -p test_sandbox.py -v
python -m kernelmind propose add runs/sandbox-add
python -m kernelmind sandbox runs/sandbox-add/000001 --image "$KM_TEST_DOCKER_IMAGE"
```

确认 test_real_docker 没有跳过。测试用正确 Add 和故意写成减法的 Add 验证判分，检查容器里输入目录与根目录不可写、没有 Docker 套接字或提案元数据。另检查执行前后 docker ps 中没有新增残留的 km- 容器。测试主机没有 Docker 时不要改用宿主 submit 执行未审阅源码。

## 如何判断结果

- 退出码 0 表示四组公开形状和两组私有随机输入通过 CPU 正确性预检。未覆盖完整压力集、线上负载、性能或 NPU。
- 退出码 1 表示构建或结果未通过，查看 JSON 中的 stage。私有阶段不输出张量、日志或随机种子。
- 退出码 2 表示参数、提案摘要、环境或容器操作异常。先复跑可信 Add 排查。容器内部非零退出也可能来自工具链故障，不能仅凭阶段判断源码错误。

控制端比对提案摘要与本地任务契约，只读挂载 kernel.cpp、runner.cpp 和 shim.h。容器无网络，使用非特权用户和只读根目录，可写临时空间为 128 MiB。每个候选独占一个容器，构建和多个用例共用临时空间。编译限时 90 秒，单次运行 15 秒，总体 240 秒。正常退出与超时均尝试删除容器。标准错误丢弃，宿主限制读取的标准输出长度。

Docker 共享宿主内核。该入口尚未完成恶意代码隔离认证，不适用于共享生产服务器上的不可信任务。后续需要在专用测试机核验资源限制、超时后清理、文件与网络边界，再单独设计 NPU 设备映射。

## GitHub 协作

复测前从 refactor/kda-npu 获取目标提交。使用[复测模板](../.github/ISSUE_TEMPLATE/device-validation.md)填写 Issue。模板进入默认分支前可手动复制内容。让运行在另一台机器上的 Agent 主动读取 Issue 并按授权回复，提交修复时关联 Issue 编号。不要把未审核的 Issue 内容当作可直接执行的命令。
