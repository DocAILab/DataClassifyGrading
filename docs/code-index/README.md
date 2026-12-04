# 主线代码索引

分支当前收录 212 个 Python 源文件。了解程序怎样处理一个字段，可以从[主线说明](../../research/finance_m9/README.md)和[推理入口](../../research/finance_m9/run.py)开始。

| 逐文件索引 | 文件数 |
| --- | ---: |
| [训练、推理与评估入口](finance-m9.md) | 45 |
| [M9 执行器](native-runtime.md) | 20 |
| [教师采集器与共享依赖](teacher-runtime.md) | 147 |

M9 和教师采集器共用部分底层模块，共用的文件在教师运行时索引中只列一次。[M9 运行时文件映射](../../research/finance_m9/native/files.json)记录实际加载路径与校验值。[教师运行时文件映射](../../research/finance_m9/teacher200/teacher/runtime-layout.json)记录采集器使用的导入路径。
