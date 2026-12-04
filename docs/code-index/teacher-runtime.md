# 教师采集器与共享依赖

[返回主线代码索引](README.md)

## research/finance_m9/teacher200/teacher/runtime/collector

| 源文件 | 作用 |
| --- | --- |
| [abstention.py](../../research/finance_m9/teacher200/teacher/runtime/collector/abstention.py) | 处理证据不足时的弃权判定。 |
| [classification_protocol.py](../../research/finance_m9/teacher200/teacher/runtime/collector/classification_protocol.py) | 描述分类请求能够使用的证据及输入输出格式。 |
| [collect_field.py](../../research/finance_m9/teacher200/teacher/runtime/collector/collect_field.py) | 在一个训练字段上运行教师采集协议，记录证据和模型回复，也可回放已保存的轨迹。 |
| [decoding.py](../../research/finance_m9/teacher200/teacher/runtime/collector/decoding.py) | 在教师采集和回放时应用同一思考词元预算。 |
| [dsl_table_protocol.py](../../research/finance_m9/teacher200/teacher/runtime/collector/dsl_table_protocol.py) | 定义或执行按表、字段查询元数据的工具调用。 |
| [dsl_table_tools.py](../../research/finance_m9/teacher200/teacher/runtime/collector/dsl_table_tools.py) | 定义或执行按表、字段查询元数据的工具调用。 |
| [evidence_followup.py](../../research/finance_m9/teacher200/teacher/runtime/collector/evidence_followup.py) | 组织可用证据及其来源，支持后续查询、比较或分类。 |
| [field_roles.py](../../research/finance_m9/teacher200/teacher/runtime/collector/field_roles.py) | 组织可用证据及其来源，支持后续查询、比较或分类。 |
| [r14_common.py](../../research/finance_m9/teacher200/teacher/runtime/collector/r14_common.py) | 为对应采集版本提供共享的读写和核对函数。 |
| [r14_science.py](../../research/finance_m9/teacher200/teacher/runtime/collector/r14_science.py) | 将对应版本的教师采集与原生回放协议衔接。 |
| [r14_wire.py](../../research/finance_m9/teacher200/teacher/runtime/collector/r14_wire.py) | 处理对应版本的实际请求、传输与响应记录。 |
| [release_inputs.py](../../research/finance_m9/teacher200/teacher/runtime/collector/release_inputs.py) | 定义发布数据的范围或载入发布版输入。 |
| [review_abstention.py](../../research/finance_m9/teacher200/teacher/runtime/collector/review_abstention.py) | 复查模型弃权的原因或依据。 |
| [role_evidence.py](../../research/finance_m9/teacher200/teacher/runtime/collector/role_evidence.py) | 组织可用证据及其来源，支持后续查询、比较或分类。 |
| [row_evidence.py](../../research/finance_m9/teacher200/teacher/runtime/collector/row_evidence.py) | 组织当前字段或来源表可用的证据并投影成模型输入。 |
| [scope_runtime.py](../../research/finance_m9/teacher200/teacher/runtime/collector/scope_runtime.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |
| [score_fields.py](../../research/finance_m9/teacher200/teacher/runtime/collector/score_fields.py) | 将已采集字段的执行结果与参考答案配对，计算类别与等级的命中情况。 |
| [selected_context_evidence.py](../../research/finance_m9/teacher200/teacher/runtime/collector/selected_context_evidence.py) | 组织当前字段或来源表可用的证据并投影成模型输入。 |
| [source_evidence.py](../../research/finance_m9/teacher200/teacher/runtime/collector/source_evidence.py) | 组织当前字段或来源表可用的证据并投影成模型输入。 |
| [source_evidence_protocol.py](../../research/finance_m9/teacher200/teacher/runtime/collector/source_evidence_protocol.py) | 组织当前字段或来源表可用的证据并投影成模型输入。 |
| [table_observation.py](../../research/finance_m9/teacher200/teacher/runtime/collector/table_observation.py) | 整理表查询观测，帮助规划器决定下一步查表动作。 |
| [table_recovery.py](../../research/finance_m9/teacher200/teacher/runtime/collector/table_recovery.py) | 整理表查询观测，帮助规划器决定下一步查表动作。 |
| [train_table_catalog.py](../../research/finance_m9/teacher200/teacher/runtime/collector/train_table_catalog.py) | 使用训练侧归档补齐可见的具名表上下文。 |

## research/finance_m9/teacher200/teacher/runtime/collector/reviews/resume04

| 源文件 | 作用 |
| --- | --- |
| [r04_policy.py](../../research/finance_m9/teacher200/teacher/runtime/collector/reviews/resume04/r04_policy.py) | 规定当前历史版本的执行策略和适用条件。 |

## research/finance_m9/teacher200/teacher/runtime/collector/tests

| 源文件 | 作用 |
| --- | --- |
| [test_abstention.py](../../research/finance_m9/teacher200/teacher/runtime/collector/tests/test_abstention.py) | 回归测试，检查 abstention 的行为。 |
| [test_dsl_table_tools.py](../../research/finance_m9/teacher200/teacher/runtime/collector/tests/test_dsl_table_tools.py) | 回归测试，检查 dsl table tools 的行为。 |
| [test_evidence_followup.py](../../research/finance_m9/teacher200/teacher/runtime/collector/tests/test_evidence_followup.py) | 回归测试，检查 evidence followup 的行为。 |
| [test_row_evidence.py](../../research/finance_m9/teacher200/teacher/runtime/collector/tests/test_row_evidence.py) | 回归测试，检查 row evidence 的行为。 |
| [test_selected_context_evidence.py](../../research/finance_m9/teacher200/teacher/runtime/collector/tests/test_selected_context_evidence.py) | 回归测试，检查 selected context evidence 的行为。 |

## research/finance_m9/teacher200/teacher/runtime/components/coverage_r13

| 源文件 | 作用 |
| --- | --- |
| [r13_common.py](../../research/finance_m9/teacher200/teacher/runtime/components/coverage_r13/r13_common.py) | 为对应采集版本提供共享的读写和核对函数。 |
| [r13_isolation.py](../../research/finance_m9/teacher200/teacher/runtime/components/coverage_r13/r13_isolation.py) | 为采集任务隔离进程和运行资源。 |
| [r13_science.py](../../research/finance_m9/teacher200/teacher/runtime/components/coverage_r13/r13_science.py) | 将对应版本的教师采集与原生回放协议衔接。 |
| [r13_wire.py](../../research/finance_m9/teacher200/teacher/runtime/components/coverage_r13/r13_wire.py) | 处理对应版本的实际请求、传输与响应记录。 |

## research/finance_m9/teacher200/teacher/runtime/components/coverage_r13/reviews/collection200_prerequisites

| 源文件 | 作用 |
| --- | --- |
| [native200.py](../../research/finance_m9/teacher200/teacher/runtime/components/coverage_r13/reviews/collection200_prerequisites/native200.py) | 接入或核对原生执行环境中的模型和工具行为。 |
| [verify200.py](../../research/finance_m9/teacher200/teacher/runtime/components/coverage_r13/reviews/collection200_prerequisites/verify200.py) | 校验本版本的运行记录、发布文件或模型训练证据。 |

## research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r10

| 源文件 | 作用 |
| --- | --- |
| [evidence_delta.py](../../research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r10/evidence_delta.py) | 组织可用证据及其来源，支持后续查询、比较或分类。 |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r10/interface.py) | 定义当前模块的模型或运行时调用接口。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r10/runtime.py) | 为所在实验装配其指定版本的运行环境。 |
| [scope_binding.py](../../research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r10/scope_binding.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |

## research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r11

| 源文件 | 作用 |
| --- | --- |
| [feedback.py](../../research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r11/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。 |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r11/interface.py) | 定义当前模块的模型或运行时调用接口。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r11/runtime.py) | 为所在实验装配其指定版本的运行环境。 |
| [source_scope.py](../../research/finance_m9/teacher200/teacher/runtime/components/evidence_consumption_r11/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |

## research/finance_m9/teacher200/teacher/runtime/components/metadata_coverage_repair_r12

| 源文件 | 作用 |
| --- | --- |
| [coverage_pool.py](../../research/finance_m9/teacher200/teacher/runtime/components/metadata_coverage_repair_r12/coverage_pool.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/metadata_coverage_repair_r12/runtime.py) | 为所在实验装配其指定版本的运行环境。 |

## research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r3/reviews

| 源文件 | 作用 |
| --- | --- |
| [availability_index.py](../../research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r3/reviews/availability_index.py) | 记录或索引当前允许使用的证据和查询结果。 |

## research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r4

| 源文件 | 作用 |
| --- | --- |
| [alias_contract.py](../../research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r4/alias_contract.py) | 定义不同命名或版本别名之间的对应要求。 |
| [campaign.py](../../research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r4/campaign.py) | 编排本版本实验的采样、更新、记录与恢复。 |
| [collect_program.py](../../research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r4/collect_program.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r4/runtime.py) | 为所在实验装配其指定版本的运行环境。 |
| [verify_program.py](../../research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r4/verify_program.py) | 校验本版本的运行记录、发布文件或模型训练证据。 |

## research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r5/reviews

| 源文件 | 作用 |
| --- | --- |
| [wire_readiness.py](../../research/finance_m9/teacher200/teacher/runtime/components/program_coldstart_r5/reviews/wire_readiness.py) | 检查请求传输、运行身份与计数是否满足要求。 |

## research/finance_m9/teacher200/teacher/runtime/components/recovery_feedback_r3

| 源文件 | 作用 |
| --- | --- |
| [feedback.py](../../research/finance_m9/teacher200/teacher/runtime/components/recovery_feedback_r3/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。 |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/recovery_feedback_r3/interface.py) | 定义当前模块的模型或运行时调用接口。 |

## research/finance_m9/teacher200/teacher/runtime/components/recovery_feedback_r4

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/recovery_feedback_r4/interface.py) | 定义当前模块的模型或运行时调用接口。 |

## research/finance_m9/teacher200/teacher/runtime/components/recovery_feedback_r5

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/recovery_feedback_r5/interface.py) | 定义当前模块的模型或运行时调用接口。 |

## research/finance_m9/teacher200/teacher/runtime/components/recovery_source_scope_r8

| 源文件 | 作用 |
| --- | --- |
| [source_scope.py](../../research/finance_m9/teacher200/teacher/runtime/components/recovery_source_scope_r8/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |

## research/finance_m9/teacher200/teacher/runtime/components/recovery_source_scope_r9

| 源文件 | 作用 |
| --- | --- |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/recovery_source_scope_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。 |
| [source_scope.py](../../research/finance_m9/teacher200/teacher/runtime/components/recovery_source_scope_r9/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |

## research/finance_m9/teacher200/teacher/runtime/components/request_retry_r9

| 源文件 | 作用 |
| --- | --- |
| [alias_contract.py](../../research/finance_m9/teacher200/teacher/runtime/components/request_retry_r9/alias_contract.py) | 定义不同命名或版本别名之间的对应要求。 |
| [campaign.py](../../research/finance_m9/teacher200/teacher/runtime/components/request_retry_r9/campaign.py) | 编排本版本实验的采样、更新、记录与恢复。 |
| [recovery_policy.py](../../research/finance_m9/teacher200/teacher/runtime/components/request_retry_r9/recovery_policy.py) | 组织失败后的状态、可用信息与恢复策略。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/request_retry_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。 |

## research/finance_m9/teacher200/teacher/runtime/components/same_information_r1

| 源文件 | 作用 |
| --- | --- |
| [collect.py](../../research/finance_m9/teacher200/teacher/runtime/components/same_information_r1/collect.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。 |
| [unlimited_runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/same_information_r1/unlimited_runtime.py) | 安装该历史版本的程序预算与执行规则。 |

## research/finance_m9/teacher200/teacher/runtime/components/same_information_r1/src

| 源文件 | 作用 |
| --- | --- |
| [guard.py](../../research/finance_m9/teacher200/teacher/runtime/components/same_information_r1/src/guard.py) | 在执行、模型适配器调用或恢复前核查限制条件。 |

## research/finance_m9/teacher200/teacher/runtime/components/same_information_r2

| 源文件 | 作用 |
| --- | --- |
| [revision.py](../../research/finance_m9/teacher200/teacher/runtime/components/same_information_r2/revision.py) | 保存或核对当前版本及对象的身份信息，以便复现。 |

## research/finance_m9/teacher200/teacher/runtime/components/same_information_r3

| 源文件 | 作用 |
| --- | --- |
| [scope_contract.py](../../research/finance_m9/teacher200/teacher/runtime/components/same_information_r3/scope_contract.py) | 定义学生与教师共同可见的查证范围。 |

## research/finance_m9/teacher200/teacher/runtime/components/same_information_r4

| 源文件 | 作用 |
| --- | --- |
| [format_runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/same_information_r4/format_runtime.py) | 处理模型实际接收的消息、候选或响应格式。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_context_contract_r1

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_context_contract_r1/interface.py) | 定义当前模块的模型或运行时调用接口。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_interface_r1

| 源文件 | 作用 |
| --- | --- |
| [contracts.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_interface_r1/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_interface_r2

| 源文件 | 作用 |
| --- | --- |
| [next_contracts.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_interface_r2/next_contracts.py) | 规定后续规划步骤允许依赖的信息和输出。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r1

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r1/interface.py) | 定义当前模块的模型或运行时调用接口。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r1/runtime.py) | 为所在实验装配其指定版本的运行环境。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r4

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r4/interface.py) | 定义当前模块的模型或运行时调用接口。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r5

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r5/interface.py) | 定义当前模块的模型或运行时调用接口。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r5/runtime.py) | 为所在实验装配其指定版本的运行环境。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r6

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r6/interface.py) | 定义当前模块的模型或运行时调用接口。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r7

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r7/interface.py) | 定义当前模块的模型或运行时调用接口。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r8

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r8/interface.py) | 定义当前模块的模型或运行时调用接口。 |

## research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r9

| 源文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r9/interface.py) | 定义当前模块的模型或运行时调用接口。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/skill_recovery20_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。 |

## research/finance_m9/teacher200/teacher/runtime/components/step_status_r8

| 源文件 | 作用 |
| --- | --- |
| [checkpoint_index.py](../../research/finance_m9/teacher200/teacher/runtime/components/step_status_r8/checkpoint_index.py) | 从历史执行记录定位真正失败的步骤，区分尚未执行的后续步骤。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2

| 源文件 | 作用 |
| --- | --- |
| [paired_eval.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/paired_eval.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。 |
| [prepare_runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/prepare_runtime.py) | 为原生执行或推理导出规定格式的输入。 |
| [training_contract.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/training_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime

| 源文件 | 作用 |
| --- | --- |
| [runtime_identity.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/runtime_identity.py) | 保存或核对当前版本及对象的身份信息，以便复现。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop

| 源文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/__init__.py) | 初始化 Python 包。 |
| [__main__.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/__main__.py) | 提供该包的命令行入口，将参数交给对应执行函数。 |
| [_vendor.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/_vendor.py) | 定位或复制指定版本的执行依赖，为实验提供一致的运行环境。 |
| [catalog_context.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/catalog_context.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。 |
| [cli.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/cli.py) | 提供该包的命令行入口，将参数交给对应执行函数。 |
| [contracts.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。 |
| [controller.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/controller.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。 |
| [execution.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/execution.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。 |
| [failure_policy.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/failure_policy.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。 |
| [planner.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/planner.py) | 生成供控制器执行的步骤或完整程序。 |
| [planning_contracts.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/planning_contracts.py) | 规定后续规划步骤允许依赖的信息和输出。 |
| [prompt_encoding.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/prompt_encoding.py) | 处理模型实际接收的消息、候选或响应格式。 |
| [recovery_context.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/recovery_context.py) | 组织失败后的状态、可用信息与恢复策略。 |
| [rejection_context.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/rejection_context.py) | 记录被拒执行的计划及原因，为后续规划提供上下文。 |
| [validation.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/validation.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor

| 源文件 | 作用 |
| --- | --- |
| [common.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/common.py) | 处理本目录共享的文件记录、读写或一致性核查。 |
| [comparison_output.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/comparison_output.py) | 解析并校验候选比较响应的结构。 |
| [evidence_roles.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/evidence_roles.py) | 组织可用证据及其来源，支持后续查询、比较或分类。 |
| [grounded_semantics.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/grounded_semantics.py) | 将输出值与已取得的原文核对，检查抽取结果的格式和依据。 |
| [pool_availability.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_availability.py) | 记录或索引当前允许使用的证据和查询结果。 |
| [pool_bindings.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_bindings.py) | 将已观测的值绑定到下一次工具调用的参数。 |
| [pool_catalog.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。 |
| [pool_metadata.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_metadata.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。 |
| [pool_runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_runtime.py) | 管理候选工具、元数据访问及原生语义执行。 |
| [study.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/study.py) | 定义实验研究使用的样本、版本或指标。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent

| 源文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/__init__.py) | 初始化 Python 包。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration

| 源文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/__init__.py) | 初始化 Python 包。 |
| [agent_loop.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/agent_loop.py) | 在预算内反复读取观测、选择一次工具调用、执行并记录状态，直到终止。 |
| [artifact_projection.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/artifact_projection.py) | 将运行过程中的轨迹转成可持久化的实验记录。 |
| [catalog.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。 |
| [category_catalog.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/category_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。 |
| [contracts.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。 |
| [metadata_lookup.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/metadata_lookup.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。 |
| [metrics.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/metrics.py) | 汇总预测指标并比较联合正确等任务结果。 |
| [model_skill_executor.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/model_skill_executor.py) | 将模型生成接入具体 Skill，取得可交还给控制器的输出。 |
| [planner.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/planner.py) | 生成供控制器执行的步骤或完整程序。 |
| [retrieval.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/retrieval.py) | 根据当前请求检索类别候选并验证返回结果。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/runtime.py) | 为所在实验装配其指定版本的运行环境。 |
| [skill_loader.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/skill_loader.py) | 加载每个 Skill 的规范并检查定义格式。 |
| [table_field_lookup.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/table_field_lookup.py) | 定义或执行按表、字段查询元数据的工具调用。 |
| [topk_selection.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/topk_selection.py) | 从已有候选或结果中进行比较和选择。 |
| [validator.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/validator.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration

| 源文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration/__init__.py) | 标记该目录为可导入的 Python 包。 |
| [run_agent_loop_batch.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration/run_agent_loop_batch.py) | 调度当前任务或一批字段的处理流程。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_evidence_20261020_r1

| 源文件 | 作用 |
| --- | --- |
| [boundary.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_evidence_20261020_r1/boundary.py) | 检查作答引用是否来自已取得的证据，以及响应结构是否合规。 |
| [engine.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_evidence_20261020_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_evidence_20261020_r2

| 源文件 | 作用 |
| --- | --- |
| [boundary.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_evidence_20261020_r2/boundary.py) | 检查作答引用是否来自已取得的证据，以及响应结构是否合规。 |
| [engine.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_evidence_20261020_r2/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_segment_pilot_20261019_r1

| 源文件 | 作用 |
| --- | --- |
| [engine.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_segment_pilot_20261019_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_state20_20261019_r1

| 源文件 | 作用 |
| --- | --- |
| [collect20.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_state20_20261019_r1/collect20.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。 |

## research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_widebudget_20261020_r1

| 源文件 | 作用 |
| --- | --- |
| [engine.py](../../research/finance_m9/teacher200/teacher/runtime/components/student_b80_eval_r2/vendor/finance_program_teacher_widebudget_20261020_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。 |

## research/finance_m9/teacher200/teacher/runtime/components/teacher_b150_r1

| 源文件 | 作用 |
| --- | --- |
| [transport.py](../../research/finance_m9/teacher200/teacher/runtime/components/teacher_b150_r1/transport.py) | 发送模型服务请求，采集响应并处理网络异常。 |

## research/finance_m9/teacher200/teacher/runtime/components/teacher_balanced_r9/lib

| 源文件 | 作用 |
| --- | --- |
| [teacher_api.py](../../research/finance_m9/teacher200/teacher/runtime/components/teacher_balanced_r9/lib/teacher_api.py) | 接入教师模型服务并记录其响应。 |

## research/finance_m9/teacher200/teacher/runtime/components/termination_repair_r14

| 源文件 | 作用 |
| --- | --- |
| [common.py](../../research/finance_m9/teacher200/teacher/runtime/components/termination_repair_r14/common.py) | 处理本目录共享的文件记录、读写或一致性核查。 |
| [evidence_delta.py](../../research/finance_m9/teacher200/teacher/runtime/components/termination_repair_r14/evidence_delta.py) | 组织可用证据及其来源，支持后续查询、比较或分类。 |
| [feedback.py](../../research/finance_m9/teacher200/teacher/runtime/components/termination_repair_r14/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。 |
| [interface.py](../../research/finance_m9/teacher200/teacher/runtime/components/termination_repair_r14/interface.py) | 定义当前模块的模型或运行时调用接口。 |
| [runtime.py](../../research/finance_m9/teacher200/teacher/runtime/components/termination_repair_r14/runtime.py) | 为所在实验装配其指定版本的运行环境。 |
| [scope_binding.py](../../research/finance_m9/teacher200/teacher/runtime/components/termination_repair_r14/scope_binding.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |
| [source_scope.py](../../research/finance_m9/teacher200/teacher/runtime/components/termination_repair_r14/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。 |
