# M9 执行器

[返回主线代码索引](README.md)

## research/finance_m9/full15

| 源文件 | 作用 |
| --- | --- |
| [prompt200.py](../../research/finance_m9/full15/prompt200.py) | 规定模型响应的序列化格式，供教师和学生的原生调用使用。 |

## research/finance_m9/full15/native

| 源文件 | 作用 |
| --- | --- |
| [budget_runtime.py](../../research/finance_m9/full15/native/budget_runtime.py) | 给原生执行过程设置规划步数限制。 |
| [budget_transform.py](../../research/finance_m9/full15/native/budget_transform.py) | 按冻结版本调整原生执行代码的预算约束，计算剩余可用步数。 |
| [dataflow.py](../../research/finance_m9/full15/native/dataflow.py) | 记录真正执行过的步骤之间的数据依赖和输出版本。 |
| [native_env.py](../../research/finance_m9/full15/native/native_env.py) | 包装原生环境，记录实际调用、参数绑定及对外可见的输出。 |
| [recovery_runtime.py](../../research/finance_m9/full15/native/recovery_runtime.py) | 保存单个回合的恢复状态，处理格式反馈并复用已有观测。 |
| [reward.py](../../research/finance_m9/full15/native/reward.py) | 在回合执行后计算可审计的结果和过程奖励，记录查询情况。 |
| [runtime.py](../../research/finance_m9/full15/native/runtime.py) | 用给定字段集合装配原生终止程序及其依赖。 |
| [support.py](../../research/finance_m9/full15/native/support.py) | 定位并加载执行器模块，为执行记录计算可复核的摘要。 |
| [unresolved_guard_01.py](../../research/finance_m9/full15/native/unresolved_guard_01.py) | 当没有新业务证据、回合以未解决状态结束且符合条件时，把它记录成正式弃权。 |

## research/finance_m9/native/files/recovery_source_scope_r9

| 源文件 | 作用 |
| --- | --- |
| [runtime.py](../../research/finance_m9/native/files/recovery_source_scope_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。 |

## research/finance_m9/native/files/student_fresh162_r5

| 源文件 | 作用 |
| --- | --- |
| [contract.py](../../research/finance_m9/native/files/student_fresh162_r5/contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。 |
| [eval_runtime.py](../../research/finance_m9/native/files/student_fresh162_r5/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。 |

## research/finance_m9/native/files/student_n100_r2

| 源文件 | 作用 |
| --- | --- |
| [common.py](../../research/finance_m9/native/files/student_n100_r2/common.py) | 处理本目录共享的文件记录、读写或一致性核查。 |
| [eval_runtime.py](../../research/finance_m9/native/files/student_n100_r2/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。 |
| [initial_identity.py](../../research/finance_m9/native/files/student_n100_r2/initial_identity.py) | 保存或核对当前版本及对象的身份信息，以便复现。 |
| [runtime.py](../../research/finance_m9/native/files/student_n100_r2/runtime.py) | 为所在实验装配其指定版本的运行环境。 |
| [scope_binding.py](../../research/finance_m9/native/files/student_n100_r2/scope_binding.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |
| [source_scope.py](../../research/finance_m9/native/files/student_n100_r2/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |

## research/finance_m9/native/files/termination_first_r2

| 源文件 | 作用 |
| --- | --- |
| [termination.py](../../research/finance_m9/native/files/termination_first_r2/termination.py) | 决定一个回合能否按原生规则结束。 |
