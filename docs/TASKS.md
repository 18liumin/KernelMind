# 添加任务与评测源文件

## 不改核心包，注册一个算子

```bash
KM_TASKS_DIR="$PWD/examples/custom-task" kernelmind tasks show square
KM_TASKS_DIR="$PWD/examples/custom-task" kernelmind run square --budget 2
```

在可信目录中复制 [square 示例](../examples/custom-task/square/)。KM_TASKS_DIR 指向任务的父目录，内置任务不能被覆盖。任务名与子目录同名，只使用小写英文、数字和下划线，首字符是字母。

|文件|内容|
|---|---|
|task.toml|schema_version=1，name、definition、languages 和 kernelmind 表。inputs 是 x 或 x 与 y，output 为 matrix 或 row。指定非负有限 atol 与 rtol。|
|baseline.json|1–12 条有序指令，格式见[实验协议](DESIGN.md)。作为基线和搜索起点。|
|reference.py|暴露 reference(x, y)，用独立的 float64 计算。返回矩阵或 (rows,1) 归约值。单输入时忽略 y。|

现有形状和类型是固定协议。新增指令仍需实现代码生成和模拟 API。修改任务后重新运行，不要复用旧状态。任务目录中的 Python 是可信代码，不要加载未审查的第三方目录。

## 提交完整源码

```bash
kernelmind submit add examples/source-add/kernel.cpp --confirm
```

与受限计算计划分开，此命令直接编译用户提供的单个 C++ 文件。先独立编译并检查任务基线，再评测提交。两个目录下的 build.log 分别用于排查。submission.json 保存源码摘要、设备指纹、阶段和各宽度配对结果。错误实现退出非零。加速未确认时仍可通过正确性验收。

CPU 使用 KM_CPU 宏，暴露 C 链接的 km_op(x,y,z,rows,n)。三个指针是 uint8_t*，行数与宽度是 uint32_t。模拟子集见 [shim.h](../runtimes/ascend/shim.h)。设备侧暴露 km_launch(stream,x,y,z,rows,n)，stream 为 void*，用传入流启动内核。见 [Add 源文件](../examples/source-add/kernel.cpp)。归约输出需在行内广播。当前无任意源码沙箱，提交只在本地运行，不会上传到榜单。

## Python 调用

```python
import numpy as np
from kernelmind.backends.execute import execute

# 使用 kernelmind generate 创建的、验证通过的可信目录
y = execute("runs/softmax-实际后缀", np.ones((3,64), dtype=np.float32))
print(y.sum(axis=1))
```

generate 只做轻量验证。最终验收用 run 或 submit。多文件工程、变长序列和有状态多输出需要新增协议，不能直接套用当前示例。

## 生成待审阅源码

`propose` 仅保存提案。默认使用本地双核模板，可在无 KDA、无 NPU、无模型账号的环境运行。每个任务使用单独的输出目录。

```bash
python -m kernelmind propose add runs/proposals-add
python -m kernelmind propose add runs/proposals-add
```

两次相同的提案返回同一目录。查看 000001/kernel.cpp 与 000001/proposal.json。元数据记录任务契约、基线与父候选摘要、生成方式和候选编号。不要原地修改已保存的候选。重复返回时保留首次记录，写入中断后可重试同一条命令。

回放已有生成结果时，用 --response 指定 UTF-8 JSON 文件，唯一允许的键为 kernel.cpp，值为完整源码字符串。文件上限为 512 KiB。以下示例把已审阅的 Add 样例封装为响应。

```bash
python -c 'import json,pathlib; print(json.dumps({"kernel.cpp":pathlib.Path("examples/source-add/kernel.cpp").read_text()}))' > runs/add-response.json
python -m kernelmind propose add runs/proposals-add --response runs/add-response.json
```

显式加 --codex 会将公开契约、基线和父候选源码发送给已配置的 Codex CLI，可能产生费用。只传入获准共享的源码。可加 --parent 指定上一版 kernel.cpp，并用 --feedback 传入 build、verify、stress 或 benchmark 阶段名。不会自动传递判分日志或隐藏输入。

输出状态 unreviewed 只表示已保存。格式检查不能证明源码正确或安全。当前 submit 以宿主权限运行，禁止将未审阅的提案直接串联到 submit。隔离执行与自动修复见[后续开发手册](NEXT.md)。
