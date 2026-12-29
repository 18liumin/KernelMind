# reducesum → rmsnorm · rejected

字段 blocks，目标 speed，后端 cpu。

原配置 {'blocks': 4, 'layout': 'stride', 'reduction': 'kahan', 'skip_y': False}

候选 {'blocks': 1, 'layout': 'stride', 'reduction': 'kahan', 'skip_y': False}

对照 passed，候选 passed。仅对 skill.json 所列环境和计划有效。
