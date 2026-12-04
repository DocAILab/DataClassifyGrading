# 金融教师与采集运行时

[返回逐文件索引](README.md) · 本页共 150 个文件。

## research/finance_teacher

| 文件 | 作用 |
| --- | --- |
| [replay.py](../../research/finance_teacher/replay.py) | 使用保存的输入和输出复演历史执行过程。<br>Replay the 25 original provider trajectories with the native teacher, without an API key.<br><code>read</code>, <code>RecordedBackend</code>, <code>replay</code>, <code>main</code> |

## research/finance_teacher/runtime/collector

| 文件 | 作用 |
| --- | --- |
| [abstention.py](../../research/finance_teacher/runtime/collector/abstention.py) | 处理证据不足时的弃权判定。<br>Produce one final category and grade for each verified business outcome.<br><code>verified_abstention</code>, <code>terms</code>, <code>catalog_choice</code>, <code>select_candidate</code>, <code>review_status</code>, <code>apply_review</code> |
| [audit_smoke_paths.py](../../research/finance_teacher/runtime/collector/audit_smoke_paths.py) | 从小测记录检查真正走过的工具步骤以及分类引用。<br>Audit executed Skill paths and classifier citations from an offline smoke score file.<br><code>read</code>, <code>family</code>, <code>core_path</code>, <code>token_distance</code>, <code>classifier_citations</code>, <code>inspect_row</code> |
| [classification_protocol.py](../../research/finance_teacher/runtime/collector/classification_protocol.py) | 描述分类请求能够使用的证据及输入输出格式。<br>Shared, label-free projection for the Bailian teacher classification experiment.<br><code>identity</code>, <code>by_id</code>, <code>project</code>, <code>use_protocol</code> |
| [dsl_table_protocol.py](../../research/finance_teacher/runtime/collector/dsl_table_protocol.py) | 定义或执行按表、字段查询元数据的工具调用。<br>Activate the shared table tool contract for new collections and their replay.<br><code>identity</code>, <code>use</code> |
| [dsl_table_tools.py](../../research/finance_teacher/runtime/collector/dsl_table_tools.py) | 定义或执行按表、字段查询元数据的工具调用。<br>Shared lookup for the mentor DSL. Only public metadata locates a table.<br><code>identity</code>, <code>install</code> |
| [evidence_followup.py](../../research/finance_teacher/runtime/collector/evidence_followup.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Versioned teacher changes for complete table reads, field search and classification.<br><code>identity</code>, <code>install_complete_context</code>, <code>project</code>, <code>use</code> |
| [field_roles.py](../../research/finance_teacher/runtime/collector/field_roles.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Expose distinct literal qualifiers when two columns end in the same attribute.<br><code>identity</code>, <code>comparisons</code>, <code>project</code>, <code>use</code> |
| [r14_common.py](../../research/finance_teacher/runtime/collector/r14_common.py) | 为对应采集版本提供共享的读写和核对函数。<br>Unique raw200 directory; immutable receipts and unchanged source loaders.<br><code>read</code>, <code>verify_freeze</code> |
| [r14_science.py](../../research/finance_teacher/runtime/collector/r14_science.py) | 将对应版本的教师采集与原生回放协议衔接。<br>R12 science and authorized200 source identity, no new prompt tuning.<br><code>runtime</code>, <code>bundle</code>, <code>build</code>, <code>verify</code> |
| [r14_wire.py](../../research/finance_teacher/runtime/collector/r14_wire.py) | 处理对应版本的实际请求、传输与响应记录。<br>Exact R13 transport, only this execution partition HTTP lease is new. |
| [release_inputs.py](../../research/finance_teacher/runtime/collector/release_inputs.py) | 定义发布数据的范围或载入发布版输入。<br>Load the immutable metadata projection for the 25 published TRAIN fields.<br><code>manifest_sha</code>, <code>verify_files</code>, <code>bundle</code>, <code>read_config</code>, <code>use_catalog</code> |
| [review_abstention.py](../../research/finance_teacher/runtime/collector/review_abstention.py) | 复查模型弃权的原因或依据。<br>Compare the final candidates once using the observed facts of a verified abstention.<br><code>ReviewUnavailable</code>, <code>prepare</code>, <code>review_input</code>, <code>suggestion</code>, <code>request_body</code>, <code>verify_review</code> |

## research/finance_teacher/runtime/collector/reviews/resume04

| 文件 | 作用 |
| --- | --- |
| [r04_policy.py](../../research/finance_teacher/runtime/collector/reviews/resume04/r04_policy.py) | 规定当前历史版本的执行策略和适用条件。<br><code>budget_type</code> |

## research/finance_teacher/runtime/collector

| 文件 | 作用 |
| --- | --- |
| [role_evidence.py](../../research/finance_teacher/runtime/collector/role_evidence.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Highlight literal relationships already present in acquired field descriptions.<br><code>identity</code>, <code>qualifier</code>, <code>project</code>, <code>use</code> |
| [row_evidence.py](../../research/finance_teacher/runtime/collector/row_evidence.py) | 组织当前字段或来源表可用的证据并投影成模型输入。<br>Give the final classifier a compact, citable view of one observed table row.<br><code>identity</code>, <code>evidence_index</code>, <code>project</code>, <code>use</code> |
| [scope_runtime.py](../../research/finance_teacher/runtime/collector/scope_runtime.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Bind the final R14 metadata provider when the native controller is constructed.<br><code>identity</code>, <code>bind_final_provider</code>, <code>use_scope</code> |
| [score_smoke.py](../../research/finance_teacher/runtime/collector/score_smoke.py) | 使用本地参考答案给已完成的小测逐题打分并汇总。<br>Score a completed, preselected teacher run offline using local TRAIN references.<br><code>score_prediction</code>, <code>prediction_totals</code>, <code>summarize</code> |
| [selected_context_evidence.py](../../research/finance_teacher/runtime/collector/selected_context_evidence.py) | 组织当前字段或来源表可用的证据并投影成模型输入。<br>Show the same already-observed selected-column descriptions to teacher and student.<br><code>identity</code>, <code>project</code>, <code>use</code> |
| [small_test.py](../../research/finance_teacher/runtime/collector/small_test.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。<br>Run a fixed, serial set of TRAIN sources with the corrected teacher protocol.<br><code>main</code> |
| [smoke.py](../../research/finance_teacher/runtime/collector/smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Run one TRAIN field through the current Bailian teacher, or replay a saved run.<br><code>exact</code>, <code>verify_inputs</code>, <code>protocols</code>, <code>worker</code>, <code>collect</code>, <code>verify</code> |
| [smoke_decoding.py](../../research/finance_teacher/runtime/collector/smoke_decoding.py) | 指定小测的数据条件或解码方式。<br>Bind an optional smoke-test thinking budget to collection and independent replay.<br><code>configure</code>, <code>verifier</code> |
| [source_evidence.py](../../research/finance_teacher/runtime/collector/source_evidence.py) | 组织当前字段或来源表可用的证据并投影成模型输入。<br>Use original training metadata to fill unused slots in named source tables.<br><code>identity</code>, <code>read</code>, <code>extend</code>, <code>project</code>, <code>use</code> |
| [source_evidence_protocol.py](../../research/finance_teacher/runtime/collector/source_evidence_protocol.py) | 组织当前字段或来源表可用的证据并投影成模型输入。<br>Choose the next evidence-acquisition step from observed table availability.<br><code>identity</code>, <code>project</code>, <code>use</code> |
| [table_observation.py](../../research/finance_teacher/runtime/collector/table_observation.py) | 整理表查询观测，帮助规划器决定下一步查表动作。<br>Serialize Skill observations and classification evidence as valid JSON strings.<br><code>identity</code>, <code>project</code>, <code>use_format</code> |
| [table_recovery.py](../../research/finance_teacher/runtime/collector/table_recovery.py) | 整理表查询观测，帮助规划器决定下一步查表动作。<br>Tell the Planner what another scoped table read can add after an actual gap.<br><code>identity</code>, <code>project</code>, <code>use</code> |

## research/finance_teacher/runtime/collector/tests

| 文件 | 作用 |
| --- | --- |
| [test_abstention.py](../../research/finance_teacher/runtime/collector/tests/test_abstention.py) | 回归测试，检查 abstention 的行为。<br><code>model_order_and_registry_grade</code>, <code>review_replaces_only_a_best_candidate_prediction</code>, <code>no_stale_or_reordered_candidate</code>, <code>abstention_without_rank_uses_observed_text_then_explicit_ties</code>, <code>closed_abstention_can_survive_an_earlier_malformed_reply</code>, <code>review_interruption_preserves_a_readable_answer_on_disk</code> |
| [test_dsl_table_tools.py](../../research/finance_teacher/runtime/collector/tests/test_dsl_table_tools.py) | 回归测试，检查 dsl table tools 的行为。<br>Exercise the shared public table contract against the native metadata provider.<br><code>public_names_then_details</code>, <code>table_name_collision_across_two_databases</code>, <code>bounded_names_and_complete_context</code> |
| [test_evidence_followup.py](../../research/finance_teacher/runtime/collector/tests/test_evidence_followup.py) | 回归测试，检查 evidence followup 的行为。<br>Regression tests for complete table context and stage-local prompt changes.<br><code>complete_context_uses_same_scope_and_preserves_the_first_read</code>, <code>prompt_changes_are_scoped_and_preserve_the_source</code>, <code>planner_sees_unread_count_only_after_a_gap</code> |
| [test_row_evidence.py](../../research/finance_teacher/runtime/collector/tests/test_row_evidence.py) | 回归测试，检查 row evidence 的行为。<br><code>only_distinct_citable_descriptions_are_indexed</code>, <code>no_projection_without_siblings_or_outside_classification</code>, <code>qualified_attributes_keep_both_roles_and_copy_only_when_needed</code> |
| [test_selected_context_evidence.py](../../research/finance_teacher/runtime/collector/tests/test_selected_context_evidence.py) | 回归测试，检查 selected context evidence 的行为。<br><code>only_previously_disclosed_eligible_descriptions</code>, <code>name_only_lookup_adds_no_details</code> |

## research/finance_teacher/runtime/collector

| 文件 | 作用 |
| --- | --- |
| [train_table_catalog.py](../../research/finance_teacher/runtime/collector/train_table_catalog.py) | 使用训练侧归档补齐可见的具名表上下文。<br>Optionally complete sparse, named training tables from the paired TRAIN archive.<br><code>identity</code>, <code>extend</code>, <code>use</code> |

## research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r10

| 文件 | 作用 |
| --- | --- |
| [evidence_delta.py](../../research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r10/evidence_delta.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Index exact current eligible source facts since the previous classifier call.<br><code>encoded</code>, <code>EvidenceDelta</code> |
| [interface.py](../../research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r10/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Keep R9/R5 native payload; add a per-rollout current-acquisition delta index.<br><code>rewrite</code>, <code>RecoverySession</code>, <code>RecoveryAdapter</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r10/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Same native rollout, local binder admission tied to the exact acquired provider.<br><code>build</code> |
| [scope_binding.py](../../research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r10/scope_binding.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Instance-local typed admission for actually acquired declared-source neighbors.<br><code>install</code> |

## research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r11

| 文件 | 作用 |
| --- | --- |
| [feedback.py](../../research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r11/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r11/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Single ablation: selector sees a compact faithful index of current raw facts.<br><code>rewrite</code>, <code>RecoverySession</code>, <code>RecoveryAdapter</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r11/runtime.py) | 为所在实验装配其指定版本的运行环境。<br><code>from pathlib</code> |
| [source_scope.py](../../research/finance_teacher/runtime/finance_program_evidence_consumption_20261024_r11/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Exact frozen R9 source provider, no lookup policy or data changes. |

## research/finance_teacher/runtime/finance_program_recovery_feedback_20261023_r3

| 文件 | 作用 |
| --- | --- |
| [feedback.py](../../research/finance_teacher/runtime/finance_program_recovery_feedback_20261023_r3/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Project only already public observations and contracts; never resolve private data.<br><code>resolve</code>, <code>project</code> |
| [interface.py](../../research/finance_teacher/runtime/finance_program_recovery_feedback_20261023_r3/interface.py) | 定义当前模块的模型或运行时调用接口。<br>R9-compatible public recovery projection and comparison output guidance.<br><code>RecoverySession</code>, <code>RecoveryAdapter</code>, <code>rewrite</code> |

## research/finance_teacher/runtime/finance_program_recovery_feedback_20261024_r4

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_recovery_feedback_20261024_r4/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Per-rollout r3 session, unchanged semantic/terminal contracts. |

## research/finance_teacher/runtime/finance_program_recovery_feedback_20261024_r5

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_recovery_feedback_20261024_r5/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Emphasize only the current request's public candidate-ID definitions.<br><code>rewrite</code>, <code>RecoverySession</code>, <code>RecoveryAdapter</code> |

## research/finance_teacher/runtime/finance_program_recovery_source_scope_20261024_r8

| 文件 | 作用 |
| --- | --- |
| [source_scope.py](../../research/finance_teacher/runtime/finance_program_recovery_source_scope_20261024_r8/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Private declared-source-group lookup; no inferred database or category facts.<br><code>SourceScopedMetadata</code> |

## research/finance_teacher/runtime/finance_program_recovery_source_scope_20261024_r9

| 文件 | 作用 |
| --- | --- |
| [runtime.py](../../research/finance_teacher/runtime/finance_program_recovery_source_scope_20261024_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Per-controller metadata injection, no global vendor or native guard mutation.<br><code>scoped_controller</code>, <code>build</code> |
| [source_scope.py](../../research/finance_teacher/runtime/finance_program_recovery_source_scope_20261024_r9/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Private declared-source-group lookup; no inferred database or category facts.<br><code>SourceScopedMetadata</code> |

## research/finance_teacher/runtime/finance_program_skill_context_contract_20261021_r1

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_skill_context_contract_20261021_r1/interface.py) | 定义当前模块的模型或运行时调用接口。<br>One prompt-only type alignment, no raw output conversion or native relaxation.<br><code>rewrite_actual</code>, <code>rewrite</code> |

## research/finance_teacher/runtime/finance_program_skill_interface_smoke_20261021_r1

| 文件 | 作用 |
| --- | --- |
| [contracts.py](../../research/finance_teacher/runtime/finance_program_skill_interface_smoke_20261021_r1/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Prompt-only serialization alignment; never repairs or relaxes model outputs.<br><code>rewrite</code>, <code>validate_output</code> |

## research/finance_teacher/runtime/finance_program_skill_interface_smoke_20261021_r2

| 文件 | 作用 |
| --- | --- |
| [next_contracts.py](../../research/finance_teacher/runtime/finance_program_skill_interface_smoke_20261021_r2/next_contracts.py) | 规定后续规划步骤允许依赖的信息和输出。<br>Typed JSON prompts and observed-only recovery hints; no output repair.<br><code>expand</code>, <code>recovery_interface</code>, <code>rewrite</code>, <code>validate_output</code> |

## research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r1

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r1/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Observed-only binding feedback. No output repair, plan veto or invented data.<br><code>rewrite</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r1/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Prospective budget-only adaptation of SHA-pinned native rollout, not old edits.<br><code>limits_remaining</code>, <code>build</code> |

## research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r4

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r4/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Exact JSON subtree interning and one typed prompt, never output repair.<br><code>dumps</code>, <code>json_string</code>, <code>pack</code>, <code>expand_packet</code>, <code>rewrite</code> |

## research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r5

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r5/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Latest type prompt plus unchanged reversible encoding and selector contract. |
| [runtime.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r5/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Keep the exact native 16 Program/32 Skill/10 Planner limits. |

## research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r6

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r6/interface.py) | 定义当前模块的模型或运行时调用接口。<br>New additive interface revision; original r5 remains immutable.<br><code>rewrite</code> |

## research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r7

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261021_r7/interface.py) | 定义当前模块的模型或运行时调用接口。<br><code>from pathlib</code> |

## research/finance_teacher/runtime/finance_program_skill_recovery20_20261022_r8

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261022_r8/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Task-scope clarification only; acquired facts and all native guards unchanged.<br><code>rewrite</code> |

## research/finance_teacher/runtime/finance_program_skill_recovery20_20261022_r9

| 文件 | 作用 |
| --- | --- |
| [interface.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261022_r9/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Project existing public contracts; never edit a model output or native state.<br><code>rewrite</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_program_skill_recovery20_20261022_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。<br><code>from pathlib</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2

| 文件 | 作用 |
| --- | --- |
| [paired_eval.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/paired_eval.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。<br>Fixed paired slots through the original H engine; no labels or teacher access.<br><code>TargetReached</code>, <code>TechnicalFailure</code>, <code>BudgetExhausted</code>, <code>load_engine</code>, <code>stage_for</code>, <code>message_bytes</code> |
| [prepare_runtime.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/prepare_runtime.py) | 为原生执行或推理导出规定格式的输入。<br>Export the fixed, label-free native evaluation inputs. Never export dossiers.<br><code>raw_bytes</code>, <code>exclusive_json</code>, <code>require</code>, <code>read_locked</code>, <code>build_inputs</code>, <code>prepare_runtime</code> |
| [training_contract.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/training_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Standard-library-only, fail-closed contracts for the single B80 continuation.<br><code>ProtocolError</code>, <code>sha256_bytes</code>, <code>canonical_json_bytes</code>, <code>file_sha256</code>, <code>Dataset</code>, <code>EncodedCompletion</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/__init__.py) | 初始化 Python 包。<br>Public CPU-safe Program orchestration entry point. |
| [__main__.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/__main__.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br><code>from cli</code> |
| [_vendor.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/_vendor.py) | 定位或复制指定版本的执行依赖，为实验提供一致的运行环境。<br>Locate the immutable local snapshot without requiring model libraries. |
| [catalog_context.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/catalog_context.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Complete P14 contracts and snapshots containing only acquired public state.<br><code>skill_library</code>, <code>pack_library</code>, <code>unpack_library</code>, <code>public_state</code> |
| [cli.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/cli.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br>Local scripted demo, or optional generation from an existing local model.<br><code>scripted_generate</code>, <code>local_generate</code>, <code>main</code> |
| [contracts.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Run limits and JSON trace; the accepted Program is immutable.<br><code>json_snapshot</code>, <code>ProgramConfig</code>, <code>ProgramTrace</code> |
| [controller.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/controller.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Bounded outer feedback loop; no Planner calls within a Program.<br><code>ProgramController</code>, <code>build_program_controller</code> |
| [execution.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/execution.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Thin bridge to real frozen binding, executor, publication and terminal guards.<br><code>ExecutionBridge</code> |
| [failure_policy.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/failure_policy.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Run-local comparison failure facts and limits; never execute a retry.<br><code>content_sha256</code>, <code>raw_sha256</code>, <code>ComparisonFailureLedger</code> |
| [planner.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/planner.py) | 生成供控制器执行的步骤或完整程序。<br>Generate one whole Program per outer attempt.<br><code>planner_messages</code> |
| [planning_contracts.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/planning_contracts.py) | 规定后续规划步骤允许依赖的信息和输出。<br>Value-free planning guidance from catalog contracts and shared static rules.<br><code>planning_contract</code> |
| [prompt_encoding.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/prompt_encoding.py) | 处理模型实际接收的消息、候选或响应格式。<br>Lossless repeated-observation references, not execution/state references.<br><code>pack_prompt</code>, <code>unpack_prompt</code> |
| [recovery_context.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/recovery_context.py) | 组织失败后的状态、可用信息与恢复策略。<br>Summarize actual outer-loop observations without proposing or executing steps.<br><code>recovery_context</code> |
| [rejection_context.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/rejection_context.py) | 记录被拒执行的计划及原因，为后续规划提供上下文。<br>Read-only summary of unexecuted model intent; never execution evidence.<br><code>rejected_program_summary</code> |
| [validation.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/validation.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Validate possible dependencies, never pretend a future retrieval succeeded.<br><code>canonical_reference</code>, <code>explicit_value_policy</code>, <code>possible_outputs</code>, <code>advance_available</code>, <code>parse_program</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime

| 文件 | 作用 |
| --- | --- |
| [runtime_identity.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/runtime_identity.py) | 保存或核对当前版本及对象的身份信息，以便复现。<br>Exclusive core/test byte identity for this explicit protocol variant.<br><code>sha</code>, <code>identity</code>, <code>verify</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor

| 文件 | 作用 |
| --- | --- |
| [common.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Pure helpers for an isolated, assistant-only semantic-Skill SFT pilot.<br><code>sha256</code>, <code>read_json</code>, <code>read_jsonl</code>, <code>write_json</code>, <code>fingerprint</code>, <code>validate_completed_adapter</code> |
| [comparison_output.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/comparison_output.py) | 解析并校验候选比较响应的结构。<br>Strict compact comparison wire parser; no registry, backend, or state access.<br><code>ComparisonOutputError</code>, <code>parse_comparison_output</code> |
| [evidence_roles.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/evidence_roles.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Source roles and a copied Top1-only comparison explanation projection.<br><code>acquired_source</code>, <code>evidence_roles</code>, <code>project_top1_evidence</code> |
| [grounded_semantics.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/grounded_semantics.py) | 将输出值与已取得的原文核对，检查抽取结果的格式和依据。<br>Versioned extractive grounding, not an automatic semantic-truth judge.<br><code>validate_value</code>, <code>valid_shape</code>, <code>make_messages</code>, <code>validate_observation</code> |
| [pool_availability.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_availability.py) | 记录或索引当前允许使用的证据和查询结果。<br>Record-local query evidence. Never accesses the private metadata lookup.<br><code>initialize</code>, <code>status</code>, <code>target_name</code>, <code>targets</code>, <code>blocked</code>, <code>observe</code> |
| [pool_bindings.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_bindings.py) | 将已观测的值绑定到下一次工具调用的参数。<br>Controller-owned argument transport; no semantic or execution decisions.<br><code>strict_equal</code>, <code>bind_call</code> |
| [pool_catalog.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Frozen P14/F66 interfaces and one-time separate contract installation.<br><code>pool_catalog</code>, <code>purpose</code>, <code>install_contracts</code> |
| [pool_metadata.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_metadata.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Private-identity, label-free access to one canonical Val metadata source.<br><code>present</code>, <code>PoolMetadata</code> |
| [pool_runtime.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_runtime.py) | 管理候选工具、元数据访问及原生语义执行。<br>Common dynamic controller, scoped metadata paths and native semantic execution.<br><code>valid_evidence_value</code>, <code>validated_evidence_values</code>, <code>acquired_raw</code>, <code>assemble_pool_evidence</code>, <code>pool_final_evidence</code>, <code>publish_state</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/__init__.py) | 初始化 Python 包。<br>agent: 数据分类分级智能体核心（schemas / taxonomy / prompts）。 |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/__init__.py) | 初始化 Python 包。<br>Static and dynamic DSL orchestration contracts and CPU test runtime. |
| [agent_loop.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/agent_loop.py) | 在预算内反复读取观测、选择一次工具调用、执行并记录状态，直到终止。<br>Observation-driven, bounded orchestration for one Tool Call per turn.<br><code>ActionError</code>, <code>EarlyStopError</code>, <code>LoopConfig</code>, <code>LoopEvent</code>, <code>LoopState</code>, <code>PolicyDecision</code> |
| [artifact_projection.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/artifact_projection.py) | 将运行过程中的轨迹转成可持久化的实验记录。<br>Project in-memory Agent Loop traces into label-isolated run artifacts.<br><code>project_trace</code> |
| [catalog.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>First-version Skill catalog used by the local planner/validator.<br><code>SkillSpec</code>, <code>default_catalog</code>, <code>dynamic_loop_catalog</code> |
| [category_catalog.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/category_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Frozen Registry views with a strict label-only Top-K information boundary.<br><code>CategoryCatalog</code> |
| [contracts.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>JSON-compatible contracts for the DSL orchestration layer.<br><code>MetadataRecord</code>, <code>ToolCall</code>, <code>Program</code>, <code>StandardEntry</code> |
| [metadata_lookup.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/metadata_lookup.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Label-isolated lookup of real field metadata for an explicit DSL call.<br><code>FieldMetadataLookup</code> |
| [metrics.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/metrics.py) | 汇总预测指标并比较联合正确等任务结果。<br>Auditable metrics for local Program execution traces.<br><code>summarize_trace</code>, <code>summarize_traces</code> |
| [model_skill_executor.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/model_skill_executor.py) | 将模型生成接入具体 Skill，取得可交还给控制器的输出。<br>Model-independent adapters for policy generation and semantic Skill execution.<br><code>SkillExecutionError</code>, <code>metadata_availability_handler</code>, <code>make_standard_search_handler</code>, <code>make_field_metadata_handler</code>, <code>make_table_fields_handler</code>, <code>parse_skill_observation</code> |
| [planner.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/planner.py) | 生成供控制器执行的步骤或完整程序。<br>Prompt construction and model-independent Program planning adapters.<br><code>PlannerError</code>, <code>PlannerResult</code>, <code>build_planner_messages</code>, <code>parse_program_response</code>, <code>PromptPlanner</code>, <code>TransformersTextGenerator</code> |
| [retrieval.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/retrieval.py) | 根据当前请求检索类别候选并验证返回结果。<br>Auditable Top-K retrieval backends for frozen standard registries.<br><code>RetrievalError</code>, <code>RetrievalResult</code>, <code>format_retrieval_query</code>, <code>validate_ranked_candidates</code>, <code>LexicalRetriever</code>, <code>CatalogModelRetriever</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>CPU-only deterministic indexes and a mock Skill executor.<br><code>KnowledgeBase</code>, <code>Observation</code>, <code>ExecutionTrace</code>, <code>MockSkillExecutor</code>, <code>execute_program</code> |
| [skill_loader.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/skill_loader.py) | 加载每个 Skill 的规范并检查定义格式。<br>Strict loader for one Markdown contract per orchestration Skill.<br><code>SkillContractError</code>, <code>SkillContract</code>, <code>SkillLoader</code> |
| [table_field_lookup.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/table_field_lookup.py) | 定义或执行按表、字段查询元数据的工具调用。<br>Label-isolated, bounded lookup of neighboring fields in one real table.<br><code>TableFieldLookup</code> |
| [topk_selection.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/topk_selection.py) | 从已有候选或结果中进行比较和选择。<br>Label-free, deterministic balanced presentation and exact vote aggregation.<br><code>balanced_options</code>, <code>ranking_scores</code>, <code>aggregate_rankings</code> |
| [validator.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/validator.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Static validation for planner-produced Programs.<br><code>ValidationIssue</code>, <code>resolve_reference</code>, <code>validate_program</code>, <code>assert_valid_program</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration/__init__.py) | 标记该目录为可导入的 Python 包。<br>CPU-only helpers for exercising orchestration contracts locally. |
| [run_agent_loop_batch.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration/run_agent_loop_batch.py) | 调度当前任务或一批字段的处理流程。<br>Run and evaluate CPU-scripted dynamic Agent Loops without loading a model.<br><code>ArtifactPaths</code>, <code>select_pilot_rows</code>, <code>pending_rows_for_resume</code>, <code>load_experiment_variants</code>, <code>build_model_controller</code>, <code>build_run_manifest</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor

| 文件 | 作用 |
| --- | --- |
| [study.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/study.py) | 定义实验研究使用的样本、版本或指标。<br>Frozen full-pool study identity and independently reconstructible metrics.<br><code>load_config</code>, <code>select_cohorts</code>, <code>adapter_route</code>, <code>execution_files</code>, <code>freeze_study</code>, <code>check_study</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r1

| 文件 | 作用 |
| --- | --- |
| [boundary.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r1/boundary.py) | 检查作答引用是否来自已取得的证据，以及响应结构是否合规。<br>Acquired-only request views and structural citation checks, not a truth oracle.<br><code>raw_json</code>, <code>digest</code>, <code>strict</code>, <code>evidence_view</code>, <code>complete_optional</code>, <code>classification_response</code> |
| [engine.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Isolated per-run wrapper; old frozen whole loop and native guards stay intact.<br><code>load</code>, <code>rollout</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r2

| 文件 | 作用 |
| --- | --- |
| [boundary.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r2/boundary.py) | 检查作答引用是否来自已取得的证据，以及响应结构是否合规。<br>Persistent per-trajectory negative evidence; immutable v1 validation is reused.<br><code>checkpoint</code>, <code>canonical</code>, <code>source_identity</code>, <code>eligible_gains</code>, <code>Guard</code> |
| [engine.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r2/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Whole native F66 loop with per-instance evidence gaps and explicit abstention.<br><code>load</code>, <code>rollout</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_segment_pilot_20261019_r1

| 文件 | 作用 |
| --- | --- |
| [engine.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_segment_pilot_20261019_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Mode-aware bounded CPU loop; immutable native F66 parser/bridge are reused.<br><code>load</code>, <code>expand</code>, <code>seed</code>, <code>mode_boundary</code>, <code>check_mode</code>, <code>messages_for</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_state20_20261019_r1

| 文件 | 作用 |
| --- | --- |
| [collect20.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_state20_20261019_r1/collect20.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。<br>One prospective20-state collection. No retries, training, keys on disk, or old writes.<br><code>raw_json</code>, <code>sha</code>, <code>save</code>, <code>read</code>, <code>load</code>, <code>program_shape</code> |

## research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_widebudget_20261020_r1

| 文件 | 作用 |
| --- | --- |
| [engine.py](../../research/finance_teacher/runtime/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_widebudget_20261020_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Wide-budget whole planner; native F66 contracts and observations unchanged.<br><code>limits_remaining</code>, <code>rollout</code> |

## research/finance_teacher/runtime/finance_program_teacher_b150_20261020_r1

| 文件 | 作用 |
| --- | --- |
| [transport.py](../../research/finance_teacher/runtime/finance_program_teacher_b150_20261020_r1/transport.py) | 发送模型服务请求，采集响应并处理网络异常。<br>One-request SSE capture with a parent-enforced deadline; no accounting policy.<br><code>CaptureStorageFailure</code>, <code>NetworkFailure</code>, <code>capture_failure</code>, <code>capture_sse</code> |

## research/finance_teacher/runtime/finance_program_teacher_balanced_20261016_r9/lib

| 文件 | 作用 |
| --- | --- |
| [teacher_api.py](../../research/finance_teacher/runtime/finance_program_teacher_balanced_20261016_r9/lib/teacher_api.py) | 接入教师模型服务并记录其响应。<br>Strict, bounded, credential-free-on-disk Bailian SSE backend.<br><code>save</code>, <code>digest</code>, <code>CompletionError</code>, <code>parse_sse</code>, <code>role</code>, <code>api_messages</code> |

## research/finance_teacher/runtime/finance_program_termination_repair_20261024_r14

| 文件 | 作用 |
| --- | --- |
| [common.py](../../research/finance_teacher/runtime/finance_program_termination_repair_20261024_r14/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [evidence_delta.py](../../research/finance_teacher/runtime/finance_program_termination_repair_20261024_r14/evidence_delta.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br><code>from pathlib</code> |
| [feedback.py](../../research/finance_teacher/runtime/finance_program_termination_repair_20261024_r14/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_teacher/runtime/finance_program_termination_repair_20261024_r14/interface.py) | 定义当前模块的模型或运行时调用接口。<br>V13: public standard descriptions for actual SELECT options, no target facts.<br><code>rewrite</code>, <code>RecoverySession</code>, <code>RecoveryAdapter</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_program_termination_repair_20261024_r14/runtime.py) | 为所在实验装配其指定版本的运行环境。<br><code>from pathlib</code> |
| [scope_binding.py](../../research/finance_teacher/runtime/finance_program_termination_repair_20261024_r14/scope_binding.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br><code>from pathlib</code> |
| [source_scope.py](../../research/finance_teacher/runtime/finance_program_termination_repair_20261024_r14/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br><code>from pathlib</code> |

## research/finance_teacher/runtime/finance_teacher_coverage_trial_20261025_r13

| 文件 | 作用 |
| --- | --- |
| [r13_common.py](../../research/finance_teacher/runtime/finance_teacher_coverage_trial_20261025_r13/r13_common.py) | 为对应采集版本提供共享的读写和核对函数。<br>Unique execution helpers. Receipts immutable; never store API credentials.<br><code>read</code>, <code>sha</code>, <code>binding</code>, <code>exact</code>, <code>put</code>, <code>load</code> |
| [r13_isolation.py](../../research/finance_teacher/runtime/finance_teacher_coverage_trial_20261025_r13/r13_isolation.py) | 为采集任务隔离进程和运行资源。<br>Real OS source isolation and exclusive worker/HTTP leases across restarts.<br><code>lease</code>, <code>run</code> |
| [r13_science.py](../../research/finance_teacher/runtime/finance_teacher_coverage_trial_20261025_r13/r13_science.py) | 将对应版本的教师采集与原生回放协议衔接。<br>Collection and independent native replay share exact frozen R12 lookup.<br><code>get_runtime</code>, <code>load_replay</code>, <code>contract</code>, <code>require_contract</code>, <code>verify_source</code> |
| [r13_wire.py](../../research/finance_teacher/runtime/finance_teacher_coverage_trial_20261025_r13/r13_wire.py) | 处理对应版本的实际请求、传输与响应记录。<br>Original one-request wire child with suspend-aware bounded parent polling.<br><code>child_args</code>, <code>capture_sse</code> |

## research/finance_teacher/runtime/finance_teacher_coverage_trial_20261025_r13/reviews/collection200_prerequisites

| 文件 | 作用 |
| --- | --- |
| [native200.py](../../research/finance_teacher/runtime/finance_teacher_coverage_trial_20261025_r13/reviews/collection200_prerequisites/native200.py) | 接入或核对原生执行环境中的模型和工具行为。<br>Private new-target identity adapter; no edits to live/frozen runtime or guards.<br><code>runtime</code>, <code>bundle</code>, <code>build</code> |
| [verify200.py](../../research/finance_teacher/runtime/finance_teacher_coverage_trial_20261025_r13/reviews/collection200_prerequisites/verify200.py) | 校验本版本的运行记录、发布文件或模型训练证据。<br>Independent raw/native/input/usage proof, without reading reference labels.<br><code>contract</code>, <code>verify</code> |

## research/finance_teacher/runtime/finance_teacher_failedcase_probe_20261024_r8

| 文件 | 作用 |
| --- | --- |
| [checkpoint_index.py](../../research/finance_teacher/runtime/finance_teacher_failedcase_probe_20261024_r8/checkpoint_index.py) | 从历史执行记录定位真正失败的步骤，区分尚未执行的后续步骤。<br>Offline shared projector: distinguish actual failed step from unexecuted tail.<br><code>rewrite</code> |

## research/finance_teacher/runtime/finance_teacher_failedcases_retry_20261024_r9

| 文件 | 作用 |
| --- | --- |
| [alias_contract.py](../../research/finance_teacher/runtime/finance_teacher_failedcases_retry_20261024_r9/alias_contract.py) | 定义不同命名或版本别名之间的对应要求。<br>Exact R4 scientific alias policy, no new prompt change. |
| [campaign.py](../../research/finance_teacher/runtime/finance_teacher_failedcases_retry_20261024_r9/campaign.py) | 编排本版本实验的采样、更新、记录与恢复。<br>Pinned R4 scientific helpers with an additive R6 output directory. |
| [recovery_policy.py](../../research/finance_teacher/runtime/finance_teacher_failedcases_retry_20261024_r9/recovery_policy.py) | 组织失败后的状态、可用信息与恢复策略。<br>Finite technical recovery; no prompt, evidence or response modifications.<br><code>allowance</code>, <code>unstarted</code>, <code>charge</code>, <code>basic</code>, <code>wait_seconds</code>, <code>ActiveWork</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_teacher_failedcases_retry_20261024_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Pinned native guards, R4 actor, one prospectively shared checkpoint projector.<br><code>CommonActor</code> |

## research/finance_teacher/runtime/finance_teacher_metadata_coverage_repair_20261025_r12

| 文件 | 作用 |
| --- | --- |
| [coverage_pool.py](../../research/finance_teacher/runtime/finance_teacher_metadata_coverage_repair_20261025_r12/coverage_pool.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Prospective original-training metadata acquisition only; no teacher-only facts.<br><code>read</code>, <code>load</code>, <code>fixture</code>, <code>lookup</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_teacher_metadata_coverage_repair_20261025_r12/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Exact old runtime until deterministic tool lookup; new data only after real GET.<br><code>build</code> |

## research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r3/reviews

| 文件 | 作用 |
| --- | --- |
| [availability_index.py](../../research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r3/reviews/availability_index.py) | 记录或索引当前允许使用的证据和查询结果。<br>CPU-only candidate; not imported by the current frozen live runtime.<br><code>build_index</code>, <code>rewrite</code> |

## research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r4

| 文件 | 作用 |
| --- | --- |
| [alias_contract.py](../../research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r4/alias_contract.py) | 定义不同命名或版本别名之间的对应要求。<br>Same positive-scope policy for all actual F66 classifier/search entry points.<br><code>project_messages</code> |
| [campaign.py](../../research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r4/campaign.py) | 编排本版本实验的采样、更新、记录与恢复。<br>Pure finite campaign and role-labelled cold-start identity checks.<br><code>attempts</code>, <code>remaining</code>, <code>audit_shared</code>, <code>group_targets</code>, <code>audit_components</code>, <code>new_admission</code> |
| [collect_program.py](../../research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r4/collect_program.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。<br>Whole native Teacher episodes; serial real provider calls and immutable raw records.<br><code>Backend</code> |
| [runtime.py](../../research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r4/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Budget-driven native rollout; unchanged typed/evidence/terminal/repeat guards.<br><code>native_context</code>, <code>parse_without_step_cap</code>, <code>unlimited_config</code>, <code>build</code>, <code>CommonActor</code>, <code>probe</code> |
| [verify_program.py](../../research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r4/verify_program.py) | 校验本版本的运行记录、发布文件或模型训练证据。<br>Independent raw-provider and native actual-message replay; no new generation.<br><code>ReplayMismatch</code>, <code>Replay</code> |

## research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r5/reviews

| 文件 | 作用 |
| --- | --- |
| [wire_readiness.py](../../research/finance_teacher/runtime/finance_teacher_program_coldstart_20261024_r5/reviews/wire_readiness.py) | 检查请求传输、运行身份与计数是否满足要求。<br>Transport/identity/accounting health is separate from original JSON syntax.<br><code>classify</code> |

## research/finance_teacher/runtime/finance_teacher_same_information_20261024_r1

| 文件 | 作用 |
| --- | --- |
| [collect.py](../../research/finance_teacher/runtime/finance_teacher_same_information_20261024_r1/collect.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。<br>One fixed stage, serial real API calls; no retries or Teacher-only context.<br><code>load</code>, <code>verify_bindings</code>, <code>transport_critical_ok</code> |

## research/finance_teacher/runtime/finance_teacher_same_information_20261024_r1/src

| 文件 | 作用 |
| --- | --- |
| [guard.py](../../research/finance_teacher/runtime/finance_teacher_same_information_20261024_r1/src/guard.py) | 在执行、模型适配器调用或恢复前核查限制条件。<br>Pure identity, one-claim and finite-campaign gates; no prompt augmentation.<br><code>canon</code>, <code>sha</code>, <code>message_sha</code>, <code>read</code>, <code>put</code>, <code>strict_json</code> |

## research/finance_teacher/runtime/finance_teacher_same_information_20261024_r1

| 文件 | 作用 |
| --- | --- |
| [unlimited_runtime.py](../../research/finance_teacher/runtime/finance_teacher_same_information_20261024_r1/unlimited_runtime.py) | 安装该历史版本的程序预算与执行规则。<br>Additive native budget-only adapter; no fixed Skill/Program step count cap.<br><code>remaining_budget</code>, <code>unlimited_config</code>, <code>parse_without_step_cap</code>, <code>build</code>, <code>native_test_fixture</code>, <code>native_static_repeat_test</code> |

## research/finance_teacher/runtime/finance_teacher_same_information_20261024_r2

| 文件 | 作用 |
| --- | --- |
| [revision.py](../../research/finance_teacher/runtime/finance_teacher_same_information_20261024_r2/revision.py) | 保存或核对当前版本及对象的身份信息，以便复现。<br>Additive shared contract and interruption accounting; no credential handling.<br><code>project_messages</code>, <code>interruption_row</code>, <code>admit_revision</code>, <code>detached_flags</code>, <code>binding</code>, <code>prepare</code> |

## research/finance_teacher/runtime/finance_teacher_same_information_20261024_r3

| 文件 | 作用 |
| --- | --- |
| [scope_contract.py](../../research/finance_teacher/runtime/finance_teacher_same_information_20261024_r3/scope_contract.py) | 定义学生与教师共同可见的查证范围。<br>Common Student/Teacher scope projection, never target-specific facts.<br><code>project_messages</code>, <code>check_reuse</code> |

## research/finance_teacher/runtime/finance_teacher_same_information_20261024_r4

| 文件 | 作用 |
| --- | --- |
| [format_runtime.py](../../research/finance_teacher/runtime/finance_teacher_same_information_20261024_r4/format_runtime.py) | 处理模型实际接收的消息、候选或响应格式。<br>Same shared R3 messages; only the documented provider output mode changes.<br><code>build_body</code>, <code>audit_input</code>, <code>audit_target</code>, <code>audit_claims</code>, <code>check_basic</code>, <code>make_admission</code> |
