# reducesum → rmsnorm · rejected

字段 reduction，目标 accuracy，后端 cpu。

原配置 {'blocks': 8, 'layout': 'range', 'reduction': 'plain', 'skip_y': True}

候选 {'blocks': 8, 'layout': 'range', 'reduction': 'kahan', 'skip_y': True}

对照 passed，候选 passed。仅对 skill.json 所列环境和计划有效。
