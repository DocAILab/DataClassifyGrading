# 金融历史 RL 实验及固定依赖

[返回逐文件索引](README.md) · 本页共 405 个文件。

## research/finance_rl_v1/analysis/diagnosis

| 文件 | 作用 |
| --- | --- |
| [analyze_01.py](../../research/finance_rl_v1/analysis/diagnosis/analyze_01.py) | 汇总并分析已生成的运行记录，按实验指标定位差异。<br>Read-only aggregation of verified GRPO and historical SFT results.<br><code>read</code>, <code>short</code>, <code>sha</code>, <code>main</code> |
| [candidate_compare_02.py](../../research/finance_rl_v1/analysis/diagnosis/candidate_compare_02.py) | 从已有候选或结果中进行比较和选择。<br>Compare last recorded candidate coverage on the 44 outcome changes.<br><code>read</code>, <code>main</code> |

## research/finance_rl_v1/analysis/evaluation

| 文件 | 作用 |
| --- | --- |
| [actual_input_audit.py](../../research/finance_rl_v1/analysis/evaluation/actual_input_audit.py) | 检查模型实际可见的输入，以及输入与任务目标之间的冲突。<br><code>validate_actual_input</code> |
| [analysis_detail_02.py](../../research/finance_rl_v1/analysis/evaluation/analysis_detail_02.py) | 汇总并分析已生成的运行记录，按实验指标定位差异。<br>Independent, local post-score comparisons; reads only audited results.<br><code>dist</code>, <code>main</code> |
| [generation_audit_policy.py](../../research/finance_rl_v1/analysis/evaluation/generation_audit_policy.py) | 检查生成或分词过程的记录与限制。<br>Audit recorded failures without either hiding them or demanding all predictions.<br><code>generation_status</code>, <code>outcome_status</code> |
| [score_grpo_01.py](../../research/finance_rl_v1/analysis/evaluation/score_grpo_01.py) | 根据该历史 GRPO 实验的运行记录计算结果。<br>Local-only Val422 scoring after every new generation and native verification.<br><code>metrics</code>, <code>main</code> |
| [trace_audit_02.py](../../research/finance_rl_v1/analysis/evaluation/trace_audit_02.py) | 汇总并分析已生成的运行记录，按实验指标定位差异。<br>Compare saved JSON traces independently of object-key serialization order.<br><code>same_trace</code> |
| [verify_local_grpo_02.py](../../research/finance_rl_v1/analysis/evaluation/verify_local_grpo_02.py) | 校验本版本的运行记录、发布文件或模型训练证据。<br>Independent exact replay and actual model-input/route checks after download.<br><code>main</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Same final162 model; forward-bounded new campaign with cumulative old usage.<br><code>ResourceFailure</code>, <code>EvaluationBackend</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [eval_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Original fresh162 cases and native contracts, with isolated repaired adapter.<br><code>prepare</code>, <code>preflight</code> |
| [evidence_delta.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/evidence_delta.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Index exact current eligible source facts since the previous classifier call.<br><code>encoded</code>, <code>EvidenceDelta</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Preserve the sealed public recovery projection without modification. |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Keep R9/R5 native payload; add a per-rollout current-acquisition delta index.<br><code>rewrite</code>, <code>RecoverySession</code>, <code>RecoveryAdapter</code> |
| [policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br>Fixed source identities, no outcome-dependent replacement or easy-case selection.<br><code>targeted</code>, <code>pending</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/preflight.py) | 在启动任务前检查必要条件及输入。<br>Zero-model CPU native and real request tokenizer acceptance before admission.<br><code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/runner.py) | 调度当前任务或一批字段的处理流程。<br>Targeted8 then separately authorized same-freeze full80, reusing8 slots exactly.<br><code>main</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Same native rollout, local binder admission tied to the exact acquired provider.<br><code>build</code> |
| [scope_binding.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/scope_binding.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Instance-local typed admission for actually acquired declared-source neighbors.<br><code>install</code> |
| [source_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Exact frozen R9 source provider, no lookup policy or data changes. |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Bounded new campaign, same UUID/shared headroom protection, no automatic retry.<br><code>prior_live</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/tests

| 文件 | 作用 |
| --- | --- |
| [test_evidence_delta.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/tests/test_evidence_delta.py) | 回归测试，检查 evidence delta 的行为。<br>Use actual archived classifier requests; no prediction/model replay.<br><code>real014_and018_new_context_indexed_against_previous_classification</code>, <code>same_facts_are_not_new_even_if_candidate_list_changes</code>, <code>every_current_fact_and_other_payload_field_retained_exactly</code>, <code>new_session_cannot_inherit_previous_case_fact_ids</code>, <code>initial_planner_bytes_remain_exact_baseline</code> |
| [test_scope_binding.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r10/tests/test_scope_binding.py) | 回归测试，检查 scope binding 的行为。<br>Real037 acquired fixture through native binder and executor, no model/GPU.<br><code>original_rejects_real_acquired_scope_and_new_binding_accepts_exact</code>, <code>real_selector_reaches_model_only_with_exact_acquired_payload</code>, <code>modified_acquired_field_rejected</code>, <code>forged_scope_marker_without_real_provider_rejected</code>, <code>unacquired_state_rejected</code>, <code>wrong_producer_rejected</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Exact inherited generator, same campaign; record this additive version honestly.<br><code>claim_put</code>, <code>EvaluationBackend</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [eval_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br><code>from pathlib</code> |
| [evidence_delta.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/evidence_delta.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br><code>from pathlib</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Single ablation: selector sees a compact faithful index of current raw facts.<br><code>rewrite</code>, <code>RecoverySession</code>, <code>RecoveryAdapter</code> |
| [policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br><code>from pathlib</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/preflight.py) | 在启动任务前检查必要条件及输入。<br><code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/runner.py) | 调度当前任务或一批字段的处理流程。<br><code>from pathlib</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/runtime.py) | 为所在实验装配其指定版本的运行环境。<br><code>from pathlib</code> |
| [scope_binding.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/scope_binding.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br><code>from pathlib</code> |
| [source_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Exact frozen R9 source provider, no lookup policy or data changes. |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Version2 inherits the original R10 admission clock and shared cumulative ledger.<br><code>prior_live</code>, <code>history_closed</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/tests

| 文件 | 作用 |
| --- | --- |
| [test_selector.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_evidence_consumption_20261024_r11/tests/test_selector.py) | 回归测试，检查 selector 的行为。<br><code>all16_select_requests_have_exact_current_source_values_no_hypotheses</code>, <code>nonselector_requests_exact_r10</code>, <code>campaign_anchor_not_new_clock</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261023_r3

| 文件 | 作用 |
| --- | --- |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261023_r3/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Project only already public observations and contracts; never resolve private data.<br><code>resolve</code>, <code>project</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261023_r3/interface.py) | 定义当前模块的模型或运行时调用接口。<br>R9-compatible public recovery projection and comparison output guidance.<br><code>RecoverySession</code>, <code>RecoveryAdapter</code>, <code>rewrite</code> |
| [smoke_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261023_r3/smoke_contract.py) | 指定小测的数据条件或解码方式。<br><code>select</code>, <code>can_start</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Evaluate already completed fresh162 weights under a new explicit evaluation window.<br><code>ResourceFailure</code>, <code>EvaluationBackend</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Load the sealed r3 public-only projection without modifying it. |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Per-rollout r3 session, unchanged semantic/terminal contracts. |
| [policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br>Fixed denominators and native gate; no labels or model output rewriting.<br><code>unique</code>, <code>gate_slots</code>, <code>gate_pass</code>, <code>pending_slots</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4/preflight.py) | 在启动任务前检查必要条件及输入。<br>New-window preflight: native targets and original tokenizer, zero model generation.<br><code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4/runner.py) | 调度当前任务或一批字段的处理流程。<br>Fixed20N gate then automatic full40 F/N, no response repair or retries.<br><code>main</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r4/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Unique shared-resource admission, real process exits, bounded eight-hour evaluation.<br><code>prior_live</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Same model backend, preserving the original bounded campaign accounting.<br><code>EvaluationBackend</code> |
| [campaign.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/campaign.py) | 编排本版本实验的采样、更新、记录与恢复。<br>Resume the same bounded round; never synthesize a fresh deadline.<br><code>resume_admission</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Emphasize only the current request's public candidate-ID definitions.<br><code>rewrite</code>, <code>RecoverySession</code>, <code>RecoveryAdapter</code> |
| [policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br><code>from pathlib</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/preflight.py) | 在启动任务前检查必要条件及输入。<br><code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/runner.py) | 调度当前任务或一批字段的处理流程。<br>Reuse verified native execution, with current common/interface/backend modules. |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Second independent version, same original campaign and actual shared GPU locks.<br><code>prior_live</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/tests

| 文件 | 作用 |
| --- | --- |
| [test_campaign.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/tests/test_campaign.py) | 回归测试，检查 campaign 的行为。<br><code>resume_never_resets_clock_or_request_anchor</code> |
| [test_candidate_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r5/tests/test_candidate_scope.py) | 回归测试，检查 candidate scope 的行为。<br><code>all_selector_options_preserved_without_private_descriptions</code>, <code>inference_scope_copies_only_supplied_definitions</code>, <code>other_skills_do_not_receive_extra_catalog</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br><code>from common</code> |
| [campaign.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/campaign.py) | 编排本版本实验的采样、更新、记录与恢复。<br><code>from common</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Expose an index of current eligible raw facts; do not adjudicate sufficiency.<br><code>rewrite</code>, <code>RecoverySession</code>, <code>RecoveryAdapter</code> |
| [policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br><code>from common</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/preflight.py) | 在启动任务前检查必要条件及输入。<br><code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/runner.py) | 调度当前任务或一批字段的处理流程。<br><code>from common</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Third causal version in the same round; original window and request ledger remain.<br><code>prior_live</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/tests

| 文件 | 作用 |
| --- | --- |
| [test_source_brief.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_feedback_20261024_r6/tests/test_source_brief.py) | 回归测试，检查 source brief 的行为。<br><code>actual_same_table_facts_visible_with_exact_ids_and_values</code>, <code>identifiers_hypotheses_counts_excluded</code>, <code>selector_keeps_its_existing_scope_not_new_fact_brief</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>New prospectively bounded round; all earlier429 calls remain explicit history.<br><code>accounted_put</code>, <code>EvaluationBackend</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [eval_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Same native R9 execution, with an instance-scoped metadata address adapter.<br><code>prepare</code>, <code>preflight</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Retain r6 prompt and per-case session exactly; only retrieval is changed. |
| [policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br><code>from common</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/preflight.py) | 在启动任务前检查必要条件及输入。<br>New source-scope native targets and real deterministic-context token fixtures.<br><code>context_fixture</code>, <code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/runner.py) | 调度当前任务或一批字段的处理流程。<br><code>from common</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Per-controller metadata injection, no global vendor or native guard mutation.<br><code>scoped_controller</code>, <code>build</code> |
| [source_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Private declared-source-group lookup; no inferred database or category facts.<br><code>SourceScopedMetadata</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Round2, first version; new prospective8h, explicit429 prior-call history.<br><code>prior_live</code>, <code>history_closed</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/tests

| 文件 | 作用 |
| --- | --- |
| [test_native_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/tests/test_native_scope.py) | 回归测试，检查 native scope 的行为。<br>One actual deterministic GET path, no model and no category shortcut.<br><code>native_metadata_get_then_table_get_preserves_guards_and_true_missing_db</code> |
| [test_source_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r7/tests/test_source_scope.py) | 回归测试，检查 source scope 的行为。<br><code>named_group_returns_actual_neighbor_without_inventing_db_or_exposing_private_id</code>, <code>unknown_none_group_never_supplies_neighbors</code>, <code>same_table_name_different_declared_group_never_joined</code>, <code>same_group_conflicting_named_table_identity_rejected</code>, <code>scope_metadata_mismatch_rejected</code>, <code>existing_complete_locator_queries_remain_exact</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>New prospectively bounded round; all earlier429 calls remain explicit history.<br><code>accounted_put</code>, <code>EvaluationBackend</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [eval_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Same native R9 execution, with an instance-scoped metadata address adapter.<br><code>prepare</code>, <code>preflight</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Retain r6 prompt and per-case session exactly; only retrieval is changed. |
| [policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br><code>from common</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/preflight.py) | 在启动任务前检查必要条件及输入。<br>New source-scope native targets and real deterministic-context token fixtures.<br><code>context_fixture</code>, <code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/runner.py) | 调度当前任务或一批字段的处理流程。<br><code>from common</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Per-controller metadata injection, no global vendor or native guard mutation.<br><code>scoped_controller</code>, <code>build</code> |
| [source_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Private declared-source-group lookup; no inferred database or category facts.<br><code>SourceScopedMetadata</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Round2, first version; new prospective8h, explicit429 prior-call history.<br><code>prior_live</code>, <code>history_closed</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/tests

| 文件 | 作用 |
| --- | --- |
| [test_native_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/tests/test_native_scope.py) | 回归测试，检查 native scope 的行为。<br>One actual deterministic GET path, no model and no category shortcut.<br><code>native_metadata_get_then_table_get_preserves_guards_and_true_missing_db</code> |
| [test_source_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r8/tests/test_source_scope.py) | 回归测试，检查 source scope 的行为。<br><code>named_group_returns_actual_neighbor_without_inventing_db_or_exposing_private_id</code>, <code>unknown_none_group_never_supplies_neighbors</code>, <code>same_table_name_different_declared_group_never_joined</code>, <code>same_group_conflicting_named_table_identity_rejected</code>, <code>scope_metadata_mismatch_rejected</code>, <code>existing_complete_locator_queries_remain_exact</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Evaluate already completed fresh162 weights under a new explicit evaluation window.<br><code>ResourceFailure</code>, <code>EvaluationBackend</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [eval_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Same native R9 execution, with an instance-scoped metadata address adapter.<br><code>prepare</code>, <code>preflight</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Exact R5 interface ablation; full native source evidence and gaps are retained. |
| [policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br><code>from common</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/preflight.py) | 在启动任务前检查必要条件及输入。<br>New source-scope native targets and real deterministic-context token fixtures.<br><code>context_fixture</code>, <code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/runner.py) | 调度当前任务或一批字段的处理流程。<br><code>from common</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Per-controller metadata injection, no global vendor or native guard mutation.<br><code>scoped_controller</code>, <code>build</code> |
| [source_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br>Private declared-source-group lookup; no inferred database or category facts.<br><code>SourceScopedMetadata</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Round2 version2: inherit R8 absolute clock, ledger and global ownership.<br><code>prior_live</code>, <code>history_closed</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/tests

| 文件 | 作用 |
| --- | --- |
| [test_ablation.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_recovery_source_scope_20261024_r9/tests/test_ablation.py) | 回归测试，检查 ablation 的行为。<br><code>real_closed_requests_exact_r5_without_losing_facts</code>, <code>same_round_anchor_not_new_root</code>, <code>original_resume_function_preserves_clock_and_rejects_expired</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Pinned native backend, only context and separately authorized stage-clock changes.<br><code>valid_stage</code>, <code>backend_class</code> |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/context_policy.py) | 约束模型推理时的上下文使用范围。<br>Finite inference-only context window; training and model config stay unchanged.<br><code>validate_context_size</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/interface.py) | 定义当前模块的模型或运行时调用接口。<br>One prompt-only type alignment, no raw output conversion or native relaxation.<br><code>rewrite_actual</code>, <code>rewrite</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Reuse original shared-lock/timeout launcher; finite48K, one90min clock.<br><code>verify</code>, <code>put</code> |
| [native_checks.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/native_checks.py) | 接入或核对原生执行环境中的模型和工具行为。<br>Delegate to unchanged native parser/type validator, never repair raw outputs.<br><code>initialize</code>, <code>validate_raw</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br>Keep original memory/identity safety profile; allow only finite48K metadata. |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>One-shot fixed old failure packets, no rollout, training, or output repair.<br><code>sha</code>, <code>preflight</code>, <code>main</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/tests

| 文件 | 作用 |
| --- | --- |
| [test_repairs.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r1/tests/test_repairs.py) | 回归测试，检查 repairs 的行为。<br><code>explicit_string_contract_on_all_three_actual_failures</code>, <code>48k_cap_is_finite_and_reserves_full_generation</code>, <code>generation_uses_actual_new_budget_guard</code>, <code>other_stages_unchanged</code>, <code>memory_envelope_is_not_relaxed</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Pinned B80 backend: finite48K, single GPU admission, unchanged weight guards.<br><code>valid_stage</code>, <code>backend_class</code> |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/context_policy.py) | 约束模型推理时的上下文使用范围。<br>Finite inference-only context window; training and model config stay unchanged.<br><code>validate_context_size</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Reuse actual inherited-lock/timeout supervision, now GPU0 only.<br><code>verify</code>, <code>put</code> |
| [native_checks.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/native_checks.py) | 接入或核对原生执行环境中的模型和工具行为。<br>Delegate to unchanged native parser/type validator, never repair raw outputs.<br><code>initialize</code>, <code>validate_raw</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>One-shot fixed old failure packets, no rollout, training, or output repair.<br><code>sha</code>, <code>preflight</code>, <code>main</code> |
| [single_loader.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/single_loader.py) | 在单卡配置下加载模型或限制其推理资源。<br>Same original BF16/80-FP32 loader; only inactive vision storage is CPU.<br><code>device_map</code>, <code>validate_placement</code>, <code>adapt_source</code>, <code>runtime_loader</code> |
| [single_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/single_policy.py) | 在单卡配置下加载模型或限制其推理资源。<br>GPU0-only inference envelope, no training permission or clock reset.<br><code>candidates</code>, <code>recheck</code>, <code>validate_admission</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/tests

| 文件 | 作用 |
| --- | --- |
| [test_single_gpu.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r2/tests/test_single_gpu.py) | 回归测试，检查 single gpu 的行为。<br><code>only_gpu0_with_unchanged_two_gib_headroom</code>, <code>actual_identity_and_memory_are_rechecked</code>, <code>inference_admission_is_one_gpu_and_original_deadline</code>, <code>only_unused_vision_is_on_cpu_and_unknown_loader_refused</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Pinned B80 backend: finite48K, single GPU admission, unchanged weight guards.<br><code>valid_stage</code>, <code>backend_class</code> |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/context_policy.py) | 约束模型推理时的上下文使用范围。<br>Finite inference-only context window; training and model config stay unchanged.<br><code>validate_context_size</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Reuse actual inherited-lock/timeout supervision, now GPU0 only.<br><code>verify</code>, <code>put</code> |
| [native_checks.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/native_checks.py) | 接入或核对原生执行环境中的模型和工具行为。<br>Delegate to unchanged native parser/type validator, never repair raw outputs.<br><code>initialize</code>, <code>validate_raw</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>One-shot fixed old failure packets, no rollout, training, or output repair.<br><code>sha</code>, <code>preflight</code>, <code>main</code> |
| [single_loader.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/single_loader.py) | 在单卡配置下加载模型或限制其推理资源。<br>GPU0 text loader with explicit PEFT map; no automatic CPU language offload.<br><code>device_map</code>, <code>adapter_device_map</code>, <code>validate_placement</code>, <code>validate_adapter_placement</code>, <code>adapt_source</code>, <code>runtime_loader</code> |
| [single_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/single_policy.py) | 在单卡配置下加载模型或限制其推理资源。<br>GPU0-only inference envelope, no training permission or clock reset.<br><code>candidates</code>, <code>recheck</code>, <code>validate_admission</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/tests

| 文件 | 作用 |
| --- | --- |
| [test_peft_map.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/tests/test_peft_map.py) | 回归测试，检查 peft map 的行为。<br><code>peft_never_auto_redispatches_language_or_lora_to_meta</code> |
| [test_single_gpu.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r3/tests/test_single_gpu.py) | 回归测试，检查 single gpu 的行为。<br><code>only_gpu0_with_unchanged_two_gib_headroom</code>, <code>actual_identity_and_memory_are_rechecked</code>, <code>inference_admission_is_one_gpu_and_original_deadline</code>, <code>only_unused_vision_is_on_cpu_and_unknown_loader_refused</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r4

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r4/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Pinned native backend, only context and separately authorized stage-clock changes.<br><code>valid_stage</code>, <code>backend_class</code> |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r4/context_policy.py) | 约束模型推理时的上下文使用范围。<br>Finite inference-only context window; training and model config stay unchanged.<br><code>validate_context_size</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r4/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Two locked inference GPUs, original cumulative clock and native backend.<br><code>verify</code>, <code>put</code> |
| [native_checks.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r4/native_checks.py) | 接入或核对原生执行环境中的模型和工具行为。<br>Delegate to unchanged native parser/type validator, never repair raw outputs.<br><code>initialize</code>, <code>validate_raw</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r4/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br>Two-card inference only:16GiB cap/card,2GiB physical headroom,10GiB weights.<br><code>candidates</code>, <code>recheck</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r4/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>One-shot fixed old failure packets, no rollout, training, or output repair.<br><code>sha</code>, <code>preflight</code>, <code>main</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Pinned native backend, only context and separately authorized stage-clock changes.<br><code>valid_stage</code>, <code>backend_class</code> |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5/context_policy.py) | 约束模型推理时的上下文使用范围。<br>Finite inference-only context window; training and model config stay unchanged.<br><code>validate_context_size</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Two locked inference GPUs, original cumulative clock and native backend.<br><code>verify</code>, <code>put</code> |
| [native_checks.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5/native_checks.py) | 接入或核对原生执行环境中的模型和工具行为。<br>Delegate to unchanged native parser/type validator, never repair raw outputs.<br><code>initialize</code>, <code>validate_raw</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br>Two-card inference only:16GiB cap/card,2GiB physical headroom,12GiB placement.<br><code>candidates</code>, <code>recheck</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>One-shot fixed old failure packets, no rollout, training, or output repair.<br><code>sha</code>, <code>preflight</code>, <code>main</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5/tests

| 文件 | 作用 |
| --- | --- |
| [test_two_gpu.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_context_contract_20261021_r5/tests/test_two_gpu.py) | 回归测试，检查 two gpu 的行为。<br><code>two_inference_cards_with_bounded_workspace_and_no_updates</code>, <code>locked_identity_and_headroom_cannot_be_waived</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_interface_smoke_20261021_r1

| 文件 | 作用 |
| --- | --- |
| [contracts.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_interface_smoke_20261021_r1/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Prompt-only serialization alignment; never repairs or relaxes model outputs.<br><code>rewrite</code>, <code>validate_output</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_interface_smoke_20261021_r1/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>One detached diagnostic worker, original shared locks and absolute deadline.<br><code>verify</code>, <code>main</code>, <code>watch</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_interface_smoke_20261021_r1/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>One fixed B80 prompt-only diagnostic: no training or teacher calls.<br><code>load</code>, <code>Adapter</code>, <code>main</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_interface_smoke_20261021_r2

| 文件 | 作用 |
| --- | --- |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_interface_smoke_20261021_r2/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Reuse original locks/absolute deadline, additionally pin reused r1 source.<br><code>verify</code> |
| [next_contracts.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_interface_smoke_20261021_r2/next_contracts.py) | 规定后续规划步骤允许依赖的信息和输出。<br>Typed JSON prompts and observed-only recovery hints; no output repair.<br><code>expand</code>, <code>recovery_interface</code>, <code>rewrite</code>, <code>validate_output</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_interface_smoke_20261021_r2/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Reuse the pinned r1 diagnostic, replace only its prompt adaptation layer. |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r1

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r1/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Separate authorized evaluation clock; preserve immutable training provenance.<br><code>valid_stage</code>, <code>backend_class</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r1/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Observed-only binding feedback. No output repair, plan veto or invented data.<br><code>rewrite</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r1/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>One new bounded validation, same established lock and resource machinery.<br><code>verify</code>, <code>put</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r1/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>One fixed 20-case student evaluation, same B80 model, no teacher or updates.<br><code>prepare</code>, <code>preflight</code>, <code>Adapter</code>, <code>main</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r1/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Prospective budget-only adaptation of SHA-pinned native rollout, not old edits.<br><code>limits_remaining</code>, <code>build</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r4

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r4/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Reuse pinned original clock/identity backend, no new inference behavior. |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r4/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Exact JSON subtree interning and one typed prompt, never output repair.<br><code>dumps</code>, <code>json_string</code>, <code>pack</code>, <code>expand_packet</code>, <code>rewrite</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r4/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>One isolated continuation, original resource admission and strict prior-exit gate.<br><code>verify</code>, <code>put</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r4/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Pinned previous fixed20 runner, new prompt module and isolated destinations. |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r4/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Reuse unchanged 16/32/10 native runtime; not a six-step ceiling. |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r4/tests

| 文件 | 作用 |
| --- | --- |
| [test_interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r4/tests/test_interface.py) | 回归测试，检查 interface 的行为。<br><code>actual_overflow_is_lossless_and_smaller</code>, <code>actual_selector_string_list_prompt</code>, <code>reference_codec_preserves_key_order_and_rejects_bad_refs</code>, <code>nested_pretty_json_strings_are_lossless_not_opaque_duplicates</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Exact B80 backend with separately authorized clock and finite48K context.<br><code>valid_stage</code>, <code>backend_class</code> |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/context_policy.py) | 约束模型推理时的上下文使用范围。<br>Reuse exact finite48K no-truncation policy, no model configuration edit. |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Latest type prompt plus unchanged reversible encoding and selector contract. |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Reuse owned timeout/process supervision; exact selected pair, new finite stage.<br><code>verify</code>, <code>put</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br>User-selected physical pair only; bounded inference, never training.<br><code>candidates</code>, <code>recheck</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>One fixed20 end-to-end run, latest prompt and 48K, no training or labels.<br><code>ResourceFailure</code>, <code>Adapter</code>, <code>main</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Keep the exact native 16 Program/32 Skill/10 Planner limits. |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/tests

| 文件 | 作用 |
| --- | --- |
| [test_resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r5/tests/test_resource_profile.py) | 回归测试，检查 resource profile 的行为。<br><code>only_exact_user_pair_in_requested_order</code>, <code>actual_two_gib_headroom_is_not_waived</code>, <code>index_reuse_does_not_select_another_uuid</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6

| 文件 | 作用 |
| --- | --- |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/context_policy.py) | 约束模型推理时的上下文使用范围。<br>Unchanged finite context guard; no truncation or enlarged deadline. |
| [failure_gate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/failure_gate.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Only prevent exact repeats of a syntactically malformed synthesis request.<br><code>RepeatedMalformedOutput</code>, <code>MalformedGate</code> |
| [guarded_adapter.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/guarded_adapter.py) | 在执行、模型适配器调用或恢复前核查限制条件。<br>Per-case adapter; locally blocked requests never inherit real GPU evidence.<br><code>GuardedAdapter</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/interface.py) | 定义当前模块的模型或运行时调用接口。<br>New additive interface revision; original r5 remains immutable.<br><code>rewrite</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>One targeted Skill check, reusing the parent's unchanged absolute deadline.<br><code>verify</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br>Unchanged exact GPU2/GPU0 resource contract from the settled parent run. |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Exactly one new Skill response, no Planner rollout or reference labels.<br><code>main</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/tests

| 文件 | 作用 |
| --- | --- |
| [test_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r6/tests/test_contract.py) | 回归测试，检查 contract 的行为。<br><code>target_prompt_short_complete_shape_and_other_skill_unchanged</code>, <code>identical_real_failure_not_regenerated_or_repaired</code>, <code>changed_input_is_not_blocked</code>, <code>valid_repeat_and_non_target_stage_unchanged</code>, <code>adapter_clears_model_metadata_when_local_guard_blocks</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7

| 文件 | 作用 |
| --- | --- |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/context_policy.py) | 约束模型推理时的上下文使用范围。<br><code>from pathlib</code> |
| [guarded_adapter.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/guarded_adapter.py) | 在执行、模型适配器调用或恢复前核查限制条件。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/interface.py) | 定义当前模块的模型或运行时调用接口。<br><code>from pathlib</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Same supervisor, also refuse any still-live initialization-failure writer.<br><code>verify</code> |
| [native_skill.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/native_skill.py) | 接入或核对原生执行环境中的模型和工具行为。<br>Targeted check's original native parser initialization.<br><code>native_skill</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br><code>from pathlib</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Only correct native-controller initialization in the targeted worker. |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/tests

| 文件 | 作用 |
| --- | --- |
| [test_native_skill.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261021_r7/tests/test_native_skill.py) | 回归测试，检查 native skill 的行为。<br><code>original_failure_rejected_and_complete_native_shape_accepted</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Same B80/48K backend, explicitly authorized new bounded inference stage. |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/context_policy.py) | 约束模型推理时的上下文使用范围。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Task-scope clarification only; acquired facts and all native guards unchanged.<br><code>rewrite</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Existing shared-lock/timeout supervision with a new finite campaign clock.<br><code>verify</code>, <code>put</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br><code>from pathlib</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Same fixed20 runner, new prompt module only; no output/metric replacement. |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/runtime.py) | 为所在实验装配其指定版本的运行环境。<br><code>from pathlib</code> |
| [success_gate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/success_gate.py) | 核对当前状态是否满足进入下一阶段的条件。<br>Local posthoc only: fixed denominator, unchanged native terminal semantics.<br><code>evaluate</code> |
| [supervisor_entry.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/supervisor_entry.py) | 监督实验进程的启动、结束和恢复。<br>Additive launch-only namespace fix; frozen inference/runtime files unchanged.<br><code>resolve_supervisor</code>, <code>verify_entry</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/tests

| 文件 | 作用 |
| --- | --- |
| [test_task_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r8/tests/test_task_scope.py) | 回归测试，检查 task scope 的行为。<br><code>classifier_distinguishes_field_definition_from_row_values</code>, <code>candidate_search_receives_same_task_definition</code>, <code>planner_reuses_facts_without_inserting_steps</code>, <code>native_insufficiency_and_invalid_citations_still_fail</code>, <code>original_malformed_synthesis_output_is_not_repaired</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Unchanged B80 generation; only the separately locked stage name differs. |
| [context_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/context_policy.py) | 约束模型推理时的上下文使用范围。<br><code>from pathlib</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/interface.py) | 定义当前模块的模型或运行时调用接口。<br>Project existing public contracts; never edit a model output or native state.<br><code>rewrite</code> |
| [launch_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/launch_smoke.py) | 启动文件名所示的评估、小测或训练任务。<br>Use the proven native supervisor namespace directly, no nested entry lookup.<br><code>verify</code>, <code>put</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br><code>from pathlib</code> |
| [run_smoke.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/run_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Exactly the settled R5 fixed20 runner, with the new root's prompt import. |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/runtime.py) | 为所在实验装配其指定版本的运行环境。<br><code>from pathlib</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/tests

| 文件 | 作用 |
| --- | --- |
| [test_projection.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_skill_recovery20_20261022_r9/tests/test_projection.py) | 回归测试，检查 projection 的行为。<br><code>real_missing_dependency_exposes_exact_existing_producer</code>, <code>real_classification_missing_key_has_complete_template</code>, <code>real_semantic_output_has_both_objects_closed</code>, <code>user_facts_and_original_object_not_modified</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_20261021_r3

| 文件 | 作用 |
| --- | --- |
| [io_utils.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_20261021_r3/io_utils.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Exclusive artifact writes; byte identity and runtime import bootstrap.<br><code>sha</code>, <code>read</code>, <code>put</code>, <code>verify</code> |
| [launch_training.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_20261021_r3/launch_training.py) | 启动文件名所示的评估、小测或训练任务。<br>One detached B80 training worker, shared locks and a non-resetting hard limit.<br><code>put</code>, <code>snapshot</code>, <code>main</code>, <code>watch</code> |
| [memory_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_20261021_r3/memory_runtime.py) | 管理本版本运行时的资源使用与配置。<br>Explicit reentrant checkpoint offload and bounded activation lifecycles.<br><code>cpu_offloaded_checkpoint</code>, <code>configure_gradient_checkpointing</code>, <code>input_gradients</code>, <code>memory_snapshot</code>, <code>write_memory_event</code> |
| [resource_gate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_20261021_r3/resource_gate.py) | 核对当前状态是否满足进入下一阶段的条件。<br>Pure two/three-card memory admission; no process or device mutation.<br><code>candidates</code>, <code>recheck</code>, <code>remaining_seconds</code> |
| [train_student.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_20261021_r3/train_student.py) | 运行所在实验的模型训练与产物保存。<br>One durable B80 continuation. No retries, model downloads or hyperparameter CLI.<br><code>exclusive_json</code>, <code>audit_tokenizer</code>, <code>completion_loss</code>, <code>global_clip</code>, <code>memory_snapshot</code>, <code>run_training</code> |
| [training_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_20261021_r3/training_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Standard-library-only, fail-closed contracts for the single B80 continuation.<br><code>ProtocolError</code>, <code>sha256_bytes</code>, <code>canonical_json_bytes</code>, <code>file_sha256</code>, <code>Dataset</code>, <code>EncodedCompletion</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2

| 文件 | 作用 |
| --- | --- |
| [eval_backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/eval_backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>One BF16 base, exact FP32 A/child tensors, base-only Skill generation.<br><code>generation_options</code>, <code>tensor_sha</code>, <code>normalized_adapter_config</code>, <code>ModelBackend</code> |
| [io_utils.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/io_utils.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Exclusive artifact writes; byte identity and runtime import bootstrap.<br><code>sha</code>, <code>read</code>, <code>put</code>, <code>verify</code> |
| [launch_evaluation.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/launch_evaluation.py) | 启动文件名所示的评估、小测或训练任务。<br>Wait for the unique successful r3, then one paired run under original deadline.<br><code>verify_files</code>, <code>parent_ready</code>, <code>main</code>, <code>watch</code> |
| [launch_training.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/launch_training.py) | 启动文件名所示的评估、小测或训练任务。<br>One detached B80 training worker, shared locks and a non-resetting hard limit.<br><code>put</code>, <code>snapshot</code>, <code>main</code>, <code>watch</code> |
| [memory_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/memory_runtime.py) | 管理本版本运行时的资源使用与配置。<br>Explicit reentrant checkpoint offload and bounded activation lifecycles.<br><code>cpu_offloaded_checkpoint</code>, <code>configure_gradient_checkpointing</code>, <code>input_gradients</code>, <code>memory_snapshot</code>, <code>write_memory_event</code> |
| [paired_eval.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/paired_eval.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。<br>Fixed paired slots through the original H engine; no labels or teacher access.<br><code>TargetReached</code>, <code>TechnicalFailure</code>, <code>BudgetExhausted</code>, <code>load_engine</code>, <code>stage_for</code>, <code>message_bytes</code> |
| [prepare_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/prepare_runtime.py) | 为原生执行或推理导出规定格式的输入。<br>Export the fixed, label-free native evaluation inputs. Never export dossiers.<br><code>raw_bytes</code>, <code>exclusive_json</code>, <code>require</code>, <code>read_locked</code>, <code>build_inputs</code>, <code>prepare_runtime</code> |
| [resource_gate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/resource_gate.py) | 核对当前状态是否满足进入下一阶段的条件。<br>Pure two/three-card memory admission; no process or device mutation.<br><code>candidates</code>, <code>recheck</code>, <code>remaining_seconds</code> |
| [training_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/training_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Standard-library-only, fail-closed contracts for the single B80 continuation.<br><code>ProtocolError</code>, <code>sha256_bytes</code>, <code>canonical_json_bytes</code>, <code>file_sha256</code>, <code>Dataset</code>, <code>EncodedCompletion</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/__init__.py) | 初始化 Python 包。<br>Public CPU-safe Program orchestration entry point. |
| [__main__.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/__main__.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br><code>from cli</code> |
| [_vendor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/_vendor.py) | 定位或复制指定版本的执行依赖，为实验提供一致的运行环境。<br>Locate the immutable local snapshot without requiring model libraries. |
| [catalog_context.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/catalog_context.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Complete P14 contracts and snapshots containing only acquired public state.<br><code>skill_library</code>, <code>pack_library</code>, <code>unpack_library</code>, <code>public_state</code> |
| [cli.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/cli.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br>Local scripted demo, or optional generation from an existing local model.<br><code>scripted_generate</code>, <code>local_generate</code>, <code>main</code> |
| [contracts.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Run limits and JSON trace; the accepted Program is immutable.<br><code>json_snapshot</code>, <code>ProgramConfig</code>, <code>ProgramTrace</code> |
| [controller.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/controller.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Bounded outer feedback loop; no Planner calls within a Program.<br><code>ProgramController</code>, <code>build_program_controller</code> |
| [execution.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/execution.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Thin bridge to real frozen binding, executor, publication and terminal guards.<br><code>ExecutionBridge</code> |
| [failure_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/failure_policy.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Run-local comparison failure facts and limits; never execute a retry.<br><code>content_sha256</code>, <code>raw_sha256</code>, <code>ComparisonFailureLedger</code> |
| [planner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/planner.py) | 生成供控制器执行的步骤或完整程序。<br>Generate one whole Program per outer attempt.<br><code>planner_messages</code> |
| [planning_contracts.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/planning_contracts.py) | 规定后续规划步骤允许依赖的信息和输出。<br>Value-free planning guidance from catalog contracts and shared static rules.<br><code>planning_contract</code> |
| [prompt_encoding.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/prompt_encoding.py) | 处理模型实际接收的消息、候选或响应格式。<br>Lossless repeated-observation references, not execution/state references.<br><code>pack_prompt</code>, <code>unpack_prompt</code> |
| [recovery_context.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/recovery_context.py) | 组织失败后的状态、可用信息与恢复策略。<br>Summarize actual outer-loop observations without proposing or executing steps.<br><code>recovery_context</code> |
| [rejection_context.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/rejection_context.py) | 记录被拒执行的计划及原因，为后续规划提供上下文。<br>Read-only summary of unexecuted model intent; never execution evidence.<br><code>rejected_program_summary</code> |
| [validation.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/program_loop/validation.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Validate possible dependencies, never pretend a future retrieval succeeded.<br><code>canonical_reference</code>, <code>explicit_value_policy</code>, <code>possible_outputs</code>, <code>advance_available</code>, <code>parse_program</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime

| 文件 | 作用 |
| --- | --- |
| [runtime_identity.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/runtime_identity.py) | 保存或核对当前版本及对象的身份信息，以便复现。<br>Exclusive core/test byte identity for this explicit protocol variant.<br><code>sha</code>, <code>identity</code>, <code>verify</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor

| 文件 | 作用 |
| --- | --- |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Pure helpers for an isolated, assistant-only semantic-Skill SFT pilot.<br><code>sha256</code>, <code>read_json</code>, <code>read_jsonl</code>, <code>write_json</code>, <code>fingerprint</code>, <code>validate_completed_adapter</code> |
| [comparison_output.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/comparison_output.py) | 解析并校验候选比较响应的结构。<br>Strict compact comparison wire parser; no registry, backend, or state access.<br><code>ComparisonOutputError</code>, <code>parse_comparison_output</code> |
| [evidence_roles.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/evidence_roles.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Source roles and a copied Top1-only comparison explanation projection.<br><code>acquired_source</code>, <code>evidence_roles</code>, <code>project_top1_evidence</code> |
| [grounded_semantics.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/grounded_semantics.py) | 将输出值与已取得的原文核对，检查抽取结果的格式和依据。<br>Versioned extractive grounding, not an automatic semantic-truth judge.<br><code>validate_value</code>, <code>valid_shape</code>, <code>make_messages</code>, <code>validate_observation</code> |
| [pool_availability.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_availability.py) | 记录或索引当前允许使用的证据和查询结果。<br>Record-local query evidence. Never accesses the private metadata lookup.<br><code>initialize</code>, <code>status</code>, <code>target_name</code>, <code>targets</code>, <code>blocked</code>, <code>observe</code> |
| [pool_bindings.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_bindings.py) | 将已观测的值绑定到下一次工具调用的参数。<br>Controller-owned argument transport; no semantic or execution decisions.<br><code>strict_equal</code>, <code>bind_call</code> |
| [pool_catalog.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Frozen P14/F66 interfaces and one-time separate contract installation.<br><code>pool_catalog</code>, <code>purpose</code>, <code>install_contracts</code> |
| [pool_metadata.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_metadata.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Private-identity, label-free access to one canonical Val metadata source.<br><code>present</code>, <code>PoolMetadata</code> |
| [pool_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/pool_runtime.py) | 管理候选工具、元数据访问及原生语义执行。<br>Common dynamic controller, scoped metadata paths and native semantic execution.<br><code>valid_evidence_value</code>, <code>validated_evidence_values</code>, <code>acquired_raw</code>, <code>assemble_pool_evidence</code>, <code>pool_final_evidence</code>, <code>publish_state</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/__init__.py) | 初始化 Python 包。<br>agent: 数据分类分级智能体核心（schemas / taxonomy / prompts）。 |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/__init__.py) | 初始化 Python 包。<br>Static and dynamic DSL orchestration contracts and CPU test runtime. |
| [agent_loop.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/agent_loop.py) | 在预算内反复读取观测、选择一次工具调用、执行并记录状态，直到终止。<br>Observation-driven, bounded orchestration for one Tool Call per turn.<br><code>ActionError</code>, <code>EarlyStopError</code>, <code>LoopConfig</code>, <code>LoopEvent</code>, <code>LoopState</code>, <code>PolicyDecision</code> |
| [artifact_projection.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/artifact_projection.py) | 将运行过程中的轨迹转成可持久化的实验记录。<br>Project in-memory Agent Loop traces into label-isolated run artifacts.<br><code>project_trace</code> |
| [catalog.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>First-version Skill catalog used by the local planner/validator.<br><code>SkillSpec</code>, <code>default_catalog</code>, <code>dynamic_loop_catalog</code> |
| [category_catalog.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/category_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Frozen Registry views with a strict label-only Top-K information boundary.<br><code>CategoryCatalog</code> |
| [contracts.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>JSON-compatible contracts for the DSL orchestration layer.<br><code>MetadataRecord</code>, <code>ToolCall</code>, <code>Program</code>, <code>StandardEntry</code> |
| [metadata_lookup.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/metadata_lookup.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Label-isolated lookup of real field metadata for an explicit DSL call.<br><code>FieldMetadataLookup</code> |
| [metrics.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/metrics.py) | 汇总预测指标并比较联合正确等任务结果。<br>Auditable metrics for local Program execution traces.<br><code>summarize_trace</code>, <code>summarize_traces</code> |
| [model_skill_executor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/model_skill_executor.py) | 将模型生成接入具体 Skill，取得可交还给控制器的输出。<br>Model-independent adapters for policy generation and semantic Skill execution.<br><code>SkillExecutionError</code>, <code>metadata_availability_handler</code>, <code>make_standard_search_handler</code>, <code>make_field_metadata_handler</code>, <code>make_table_fields_handler</code>, <code>parse_skill_observation</code> |
| [planner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/planner.py) | 生成供控制器执行的步骤或完整程序。<br>Prompt construction and model-independent Program planning adapters.<br><code>PlannerError</code>, <code>PlannerResult</code>, <code>build_planner_messages</code>, <code>parse_program_response</code>, <code>PromptPlanner</code>, <code>TransformersTextGenerator</code> |
| [retrieval.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/retrieval.py) | 根据当前请求检索类别候选并验证返回结果。<br>Auditable Top-K retrieval backends for frozen standard registries.<br><code>RetrievalError</code>, <code>RetrievalResult</code>, <code>format_retrieval_query</code>, <code>validate_ranked_candidates</code>, <code>LexicalRetriever</code>, <code>CatalogModelRetriever</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>CPU-only deterministic indexes and a mock Skill executor.<br><code>KnowledgeBase</code>, <code>Observation</code>, <code>ExecutionTrace</code>, <code>MockSkillExecutor</code>, <code>execute_program</code> |
| [skill_loader.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/skill_loader.py) | 加载每个 Skill 的规范并检查定义格式。<br>Strict loader for one Markdown contract per orchestration Skill.<br><code>SkillContractError</code>, <code>SkillContract</code>, <code>SkillLoader</code> |
| [table_field_lookup.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/table_field_lookup.py) | 定义或执行按表、字段查询元数据的工具调用。<br>Label-isolated, bounded lookup of neighboring fields in one real table.<br><code>TableFieldLookup</code> |
| [topk_selection.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/topk_selection.py) | 从已有候选或结果中进行比较和选择。<br>Label-free, deterministic balanced presentation and exact vote aggregation.<br><code>balanced_options</code>, <code>ranking_scores</code>, <code>aggregate_rankings</code> |
| [validator.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/agent/orchestration/validator.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Static validation for planner-produced Programs.<br><code>ValidationIssue</code>, <code>resolve_reference</code>, <code>validate_program</code>, <code>assert_valid_program</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration/__init__.py) | 标记该目录为可导入的 Python 包。<br>CPU-only helpers for exercising orchestration contracts locally. |
| [run_agent_loop_batch.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/runtime/code/script/orchestration/run_agent_loop_batch.py) | 调度当前任务或一批字段的处理流程。<br>Run and evaluate CPU-scripted dynamic Agent Loops without loading a model.<br><code>ArtifactPaths</code>, <code>select_pilot_rows</code>, <code>pending_rows_for_resume</code>, <code>load_experiment_variants</code>, <code>build_model_controller</code>, <code>build_run_manifest</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor

| 文件 | 作用 |
| --- | --- |
| [study.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_student_grpo_20261017_r3/runtime/vendor/study.py) | 定义实验研究使用的样本、版本或指标。<br>Frozen full-pool study identity and independently reconstructible metrics.<br><code>load_config</code>, <code>select_cohorts</code>, <code>adapter_route</code>, <code>execution_files</code>, <code>freeze_study</code>, <code>check_study</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r1

| 文件 | 作用 |
| --- | --- |
| [boundary.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r1/boundary.py) | 检查作答引用是否来自已取得的证据，以及响应结构是否合规。<br>Acquired-only request views and structural citation checks, not a truth oracle.<br><code>raw_json</code>, <code>digest</code>, <code>strict</code>, <code>evidence_view</code>, <code>complete_optional</code>, <code>classification_response</code> |
| [engine.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Isolated per-run wrapper; old frozen whole loop and native guards stay intact.<br><code>load</code>, <code>rollout</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r2

| 文件 | 作用 |
| --- | --- |
| [boundary.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r2/boundary.py) | 检查作答引用是否来自已取得的证据，以及响应结构是否合规。<br>Persistent per-trajectory negative evidence; immutable v1 validation is reused.<br><code>checkpoint</code>, <code>canonical</code>, <code>source_identity</code>, <code>eligible_gains</code>, <code>Guard</code> |
| [engine.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_evidence_20261020_r2/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Whole native F66 loop with per-instance evidence gaps and explicit abstention.<br><code>load</code>, <code>rollout</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_segment_pilot_20261019_r1

| 文件 | 作用 |
| --- | --- |
| [engine.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_segment_pilot_20261019_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Mode-aware bounded CPU loop; immutable native F66 parser/bridge are reused.<br><code>load</code>, <code>expand</code>, <code>seed</code>, <code>mode_boundary</code>, <code>check_mode</code>, <code>messages_for</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_state20_20261019_r1

| 文件 | 作用 |
| --- | --- |
| [collect20.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_state20_20261019_r1/collect20.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。<br>One prospective20-state collection. No retries, training, keys on disk, or old writes.<br><code>raw_json</code>, <code>sha</code>, <code>save</code>, <code>read</code>, <code>load</code>, <code>program_shape</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_widebudget_20261020_r1

| 文件 | 作用 |
| --- | --- |
| [engine.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_b80_eval_20261021_r2/vendor/finance_program_teacher_widebudget_20261020_r1/engine.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Wide-budget whole planner; native F66 contracts and observations unchanged.<br><code>limits_remaining</code>, <code>rollout</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3

| 文件 | 作用 |
| --- | --- |
| [contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>New162 identities, full-epoch batching and source/group separation.<br><code>sha</code>, <code>raw</code>, <code>verify_bytes</code>, <code>put</code>, <code>batches</code>, <code>divisor</code> |
| [dataset_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/dataset_contract.py) | 定义、读取或验证此训练任务的数据集及配置。<br>Offline preparation contracts; no model, network, GPU or original-file writes.<br><code>sha</code>, <code>message_sha</code>, <code>validate_program</code>, <code>load_rows</code>, <code>partition</code>, <code>plan_batches</code> |
| [deps.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/deps.py) | 定位或复制指定版本的执行依赖，为实验提供一致的运行环境。<br>Only already validated library code, never old supervision or adapters. |
| [eval_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Unmodified R9 runtime with this experiment's isolated initial states.<br><code>load</code>, <code>prepare</code>, <code>preflight</code> |
| [evaluate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/evaluate.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。<br>Fixed isolated40 F/N paired evaluation, automatically after successful SFT.<br><code>ResourceFailure</code>, <code>Adapter</code>, <code>run</code> |
| [model_backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/model_backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>One base and only the new final adapter; base-only versus new Planner.<br><code>generation_options</code>, <code>ModelBackend</code> |
| [prepare.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/prepare.py) | 准备本实验所需的字段、输入或运行目录。<br>Prepare original162 text plus label-free disjoint public metadata evaluation.<br><code>group</code>, <code>main</code> |
| [recovery_safety.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/recovery_safety.py) | 在执行、模型适配器调用或恢复前核查限制条件。<br>Atomic optimizer-boundary checkpoints. No model loading or automatic restart.<br><code>HostMemoryWait</code>, <code>require_host_headroom</code>, <code>save_checkpoint</code>, <code>load_checkpoint</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br>Three-card shared admission with explicit caps and actual 2GiB headroom.<br><code>candidates</code>, <code>recheck</code> |
| [runtime_safety.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/runtime_safety.py) | 在执行、模型适配器调用或恢复前核查限制条件。<br>Fail closed on shared-resource pressure; persist complete optimizer boundaries.<br><code>validate_resources</code>, <code>guard_resources</code>, <code>persist_boundary</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Unique bounded fresh162 training followed automatically by fixed evaluation.<br><code>verify</code>, <code>snapshot</code>, <code>lock_combo</code>, <code>require_training_complete</code>, <code>worker</code>, <code>main</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/tests

| 文件 | 作用 |
| --- | --- |
| [test_gpu_pin.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/tests/test_gpu_pin.py) | 回归测试，检查 gpu pin 的行为。<br><code>exact_user_cards_and_uuid_fail_closed</code> |
| [test_recovery_safety.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/tests/test_recovery_safety.py) | 回归测试，检查 recovery safety 的行为。<br><code>model_optimizer_rng_resume_matches_uninterrupted</code>, <code>changed_data_is_rejected</code>, <code>corrupt_bytes_rejected_before_deserialization</code>, <code>existing_checkpoint_never_overwritten</code>, <code>partial_bundle_is_not_loadable</code>, <code>accumulated_gradients_cannot_be_silently_dropped</code> |
| [test_runtime_safety.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/tests/test_runtime_safety.py) | 回归测试，检查 runtime safety 的行为。<br><code>low_host_or_gpu_blocks</code>, <code>boundary_clears_grad_and_saves_real_optimizer</code>, <code>trainer_has_real_micro_guards_and_per_step_checkpoint</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3

| 文件 | 作用 |
| --- | --- |
| [token_audit.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/token_audit.py) | 检查生成或分词过程的记录与限制。<br>Actual pinned local CPU tokenizer; no model/CUDA and no truncation.<br><code>tokenizer</code>, <code>main</code> |
| [train.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r3/train.py) | 运行所在实验的模型训练与产物保存。<br>Authorized fresh162 rerun; atomic checkpoints at every optimizer boundary.<br><code>tensor_sha</code>, <code>configure_devices</code>, <code>load_model</code>, <code>run</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5

| 文件 | 作用 |
| --- | --- |
| [contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>New162 identities, full-epoch batching and source/group separation.<br><code>sha</code>, <code>raw</code>, <code>verify_bytes</code>, <code>put</code>, <code>batches</code>, <code>divisor</code> |
| [dataset_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/dataset_contract.py) | 定义、读取或验证此训练任务的数据集及配置。<br>Offline preparation contracts; no model, network, GPU or original-file writes.<br><code>sha</code>, <code>message_sha</code>, <code>validate_program</code>, <code>load_rows</code>, <code>partition</code>, <code>plan_batches</code> |
| [deps.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/deps.py) | 定位或复制指定版本的执行依赖，为实验提供一致的运行环境。<br>Only already validated library code, never old supervision or adapters. |
| [eval_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Unmodified R9 runtime with this experiment's isolated initial states.<br><code>load</code>, <code>prepare</code>, <code>preflight</code> |
| [evaluate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/evaluate.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。<br>Fixed isolated40 F/N paired evaluation, automatically after successful SFT.<br><code>ResourceFailure</code>, <code>Adapter</code>, <code>run</code> |
| [host_cache.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/host_cache.py) | 管理反向传播后可释放的主机内存缓存。<br>Release inactive pinned-host allocations after a completed backward pass.<br><code>trim_host_cache</code> |
| [model_backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/model_backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>One base and only the new final adapter; base-only versus new Planner.<br><code>generation_options</code>, <code>ModelBackend</code> |
| [prepare.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/prepare.py) | 准备本实验所需的字段、输入或运行目录。<br>Prepare original162 text plus label-free disjoint public metadata evaluation.<br><code>group</code>, <code>main</code> |
| [recovery_safety.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/recovery_safety.py) | 在执行、模型适配器调用或恢复前核查限制条件。<br>Atomic optimizer-boundary checkpoints. No model loading or automatic restart.<br><code>HostMemoryWait</code>, <code>require_host_headroom</code>, <code>save_checkpoint</code>, <code>load_checkpoint</code> |
| [resource_profile.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/resource_profile.py) | 管理本版本运行时的资源使用与配置。<br>Three-card shared admission with explicit caps and actual 2GiB headroom.<br><code>candidates</code>, <code>recheck</code> |
| [resume_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/resume_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Identity and whole-optimizer boundaries for the single step08 continuation.<br><code>validate_resume</code>, <code>remaining_batches</code>, <code>verify_restored</code> |
| [runtime_safety.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/runtime_safety.py) | 在执行、模型适配器调用或恢复前核查限制条件。<br>Fail closed on shared-resource pressure; persist complete optimizer boundaries.<br><code>validate_resources</code>, <code>guard_resources</code>, <code>persist_boundary</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Unique bounded fresh162 training followed automatically by fixed evaluation.<br><code>verify</code>, <code>snapshot</code>, <code>lock_combo</code>, <code>require_training_complete</code>, <code>worker</code>, <code>main</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/tests

| 文件 | 作用 |
| --- | --- |
| [test_recovery_safety.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/tests/test_recovery_safety.py) | 回归测试，检查 recovery safety 的行为。<br><code>model_optimizer_rng_resume_matches_uninterrupted</code>, <code>changed_data_is_rejected</code>, <code>corrupt_bytes_rejected_before_deserialization</code>, <code>existing_checkpoint_never_overwritten</code>, <code>partial_bundle_is_not_loadable</code>, <code>accumulated_gradients_cannot_be_silently_dropped</code> |
| [test_resume_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/tests/test_resume_contract.py) | 回归测试，检查 resume contract 的行为。<br><code>exact128_prefix_is_only_boundary</code>, <code>wrong_prefix_is_rejected</code>, <code>new_window_is_rejected</code>, <code>source_identity_mismatch_rejected</code>, <code>only34_samples_in_three_updates</code>, <code>any_three_bf16_gpus_without_lowering_headroom</code> |
| [test_runtime_safety.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/tests/test_runtime_safety.py) | 回归测试，检查 runtime safety 的行为。<br><code>low_host_or_gpu_blocks</code>, <code>boundary_clears_grad_and_saves_real_optimizer</code>, <code>trainer_has_real_micro_guards_and_per_step_checkpoint</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5

| 文件 | 作用 |
| --- | --- |
| [token_audit.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/token_audit.py) | 检查生成或分词过程的记录与限制。<br>Actual pinned local CPU tokenizer; no model/CUDA and no truncation.<br><code>tokenizer</code>, <code>main</code> |
| [train.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_fresh162_20261022_r5/train.py) | 运行所在实验的模型训练与产物保存。<br>Authorized fresh162 rerun; atomic checkpoints at every optimizer boundary.<br><code>tensor_sha</code>, <code>configure_devices</code>, <code>load_model</code>, <code>run</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_merge162_local_20261022_r1

| 文件 | 作用 |
| --- | --- |
| [dataset_contract.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_merge162_local_20261022_r1/dataset_contract.py) | 定义、读取或验证此训练任务的数据集及配置。<br>Offline preparation contracts; no model, network, GPU or original-file writes.<br><code>sha</code>, <code>message_sha</code>, <code>validate_program</code>, <code>load_rows</code>, <code>partition</code>, <code>plan_batches</code> |
| [prepare.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_merge162_local_20261022_r1/prepare.py) | 准备本实验所需的字段、输入或运行目录。<br>Offline audit/materialization only. No train, launch or remote command exists.<br><code>read_bound</code>, <code>binding</code>, <code>load_bundle</code>, <code>audit</code>, <code>write_json</code>, <code>write_prepared</code> |
| [verify_local.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_merge162_local_20261022_r1/verify_local.py) | 校验本版本的运行记录、发布文件或模型训练证据。<br>Independent offline byte/partition verification; no preparation helpers imported. |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2

| 文件 | 作用 |
| --- | --- |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Reuse trained N backend unchanged; all new calls use shared old ledger.<br><code>claim_put</code>, <code>EvaluationBackend</code>, <code>generate</code> |
| [common.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br><code>sha</code>, <code>put</code>, <code>verify</code> |
| [eval_runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/eval_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Same frozen execution engine,100 public initial targets, no baseline arm.<br><code>prepare</code>, <code>preflight</code> |
| [evidence_delta.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/evidence_delta.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br><code>from pathlib</code> |
| [feedback.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/feedback.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br><code>from pathlib</code> |
| [initial_identity.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/initial_identity.py) | 保存或核对当前版本及对象的身份信息，以便复现。<br>Restore the original canonical initial-state ordering, never alter source values.<br><code>load_inputs</code> |
| [interface.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/interface.py) | 定义当前模块的模型或运行时调用接口。<br><code>from pathlib</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/preflight.py) | 在启动任务前检查必要条件及输入。<br><code>run</code> |
| [prepare.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/prepare.py) | 准备本实验所需的字段、输入或运行目录。<br>Prepare original metadata initial states; no labels or SFT targets sent to model.<br><code>main</code> |
| [run_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/run_policy.py) | 规定当前历史版本的执行策略和适用条件。<br>Keep every N100 denominator and immutable reuse; never replace failures.<br><code>pending</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/runner.py) | 调度当前任务或一批字段的处理流程。<br>N-only100 actual evaluation, immutable8 reused and92 new slots.<br><code>main</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/runtime.py) | 为所在实验装配其指定版本的运行环境。<br><code>from pathlib</code> |
| [scope_binding.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/scope_binding.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br><code>from pathlib</code> |
| [selection_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/selection_policy.py) | 从已有候选或结果中进行比较和选择。<br>Label-free fixed100 N-only:46 train-isolated groups and54 train-seen groups.<br><code>raw</code>, <code>group</code>, <code>build</code> |
| [source_scope.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/source_scope.py) | 限制字段、表和证据的可访问范围，并处理相应绑定。<br><code>from pathlib</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Unique N100 inference, unchanged campaign deadline and shared resource locks.<br><code>prior_live</code>, <code>history_closed</code>, <code>main</code>, <code>watch</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/tests

| 文件 | 作用 |
| --- | --- |
| [test_initial_order.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/tests/test_initial_order.py) | 回归测试，检查 initial order 的行为。<br><code>original_initial_state_serialization_exact_not_only_json_equal</code> |
| [test_selection.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_n100_20261024_r2/tests/test_selection.py) | 回归测试，检查 selection 的行为。<br><code>single_arm100_not_legacy_dual80</code>, <code>real_46_54_unique_source_group_strata</code>, <code>exact_eight_reuse_in_original_positions</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1

| 文件 | 作用 |
| --- | --- |
| [archive.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/archive.py) | 整理并封装当前实验的交付文件，供复核、移交或执行。<br>After writer exit, snapshot all frozen code, logs, inputs, calls, routes and traces.<br><code>main</code> |
| [backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Full-context frozen local generation with measured Planner-only LoRA routing.<br><code>layer_state</code>, <code>RoutedBackend</code> |
| [evaluate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/evaluate.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。<br>One pair per source, real frozen F66 execution; no labels or scoring.<br><code>main</code> |
| [full_results.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/full_results.py) | 汇总两套已结束的评估归档，使用已有响应复演控制器。<br>Local post-exit aggregation of two immutable archives; model-free controller replay.<br><code>local_replay</code>, <code>collect</code>, <code>result</code> |
| [full_validation.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/full_validation.py) | 规定完整验证阶段使用的数据与执行条件。<br>Fixed full422 contracts. No inference, labels fetched remotely, or model imports.<br><code>no_labels</code>, <code>partition</code>, <code>reuse_identity</code>, <code>anchor_identity</code>, <code>copy_exclusive</code>, <code>safe_members</code> |
| [gate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/gate.py) | 核对当前状态是否满足进入下一阶段的条件。<br>Pure fail-closed evaluation authorization and routing gates.<br><code>training_ready</code>, <code>enabled_for</code>, <code>validate_ids</code>, <code>eos_options</code>, <code>validate_adapter_files</code>, <code>validate_lora_inventory</code> |
| [historical.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/historical.py) | 读取或比较本实验依赖的历史记录。<br>No-API replay regression of a prior real grounded training-source trajectory.<br><code>prepare</code>, <code>audit</code> |
| [io_utils.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/io_utils.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Exclusive artifact writes; byte identity and runtime import bootstrap.<br><code>sha</code>, <code>read</code>, <code>put</code>, <code>verify</code> |
| [metrics.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/metrics.py) | 汇总预测指标并比较联合正确等任务结果。<br>Post-run local-only labels; all failures retain the fixed denominator.<br><code>macro</code>, <code>score</code>, <code>paired</code> |
| [package.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/package.py) | 整理并封装当前实验的交付文件，供复核、移交或执行。<br>Explicit no-gold allowlist and immutable evaluation package preparation.<br><code>prepare</code>, <code>freeze</code> |
| [parent_acceptance.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/parent_acceptance.py) | 检查父实验或基础版本是否满足继承条件。<br>Read-only acceptance of the completed first-SFT evaluation and its training anchor.<br><code>execution_config_identity</code>, <code>process_live</code>, <code>member_recheck</code>, <code>archive_identity</code>, <code>writers_stopped</code>, <code>parent_evidence</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/preflight.py) | 在启动任务前检查必要条件及输入。<br>CPU-only full initial supplementary342 encoding using the original message builder.<br><code>initial_messages</code>, <code>main</code> |
| [replay.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/replay.py) | 使用保存的输入和输出复演历史执行过程。<br>Independent recorded-I/O replay; never loads a GPU or a model.<br><code>validate_record</code>, <code>Recorded</code>, <code>audit_run</code>, <code>main</code> |
| [verify_training.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/verify_training.py) | 校验本版本的运行记录、发布文件或模型训练证据。<br>CPU-only replacement audit for PEFT-normalized target suffix serialization.<br><code>main</code> |
| [watch.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_student_val422_eval_20261017_r1/watch.py) | 监测任务进度及完成状态。<br>Unique detached CPU supervisor: accept old80, lock GPU0, run/replay new342 once.<br><code>now</code>, <code>live</code>, <code>event</code>, <code>accept_parent</code>, <code>resource</code>, <code>stage</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2

| 文件 | 作用 |
| --- | --- |
| [live_backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2/live_backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>New bounded N-only inference window using the unchanged final162 adapter.<br><code>ResourceFailure</code>, <code>EvaluationBackend</code> |
| [offline_replay.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2/offline_replay.py) | 使用保存的输入和输出复演历史执行过程。<br>Exact original SFT response replay followed by the changed execution policy.<br><code>main</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2/preflight.py) | 在启动任务前检查必要条件及输入。<br>CPU-only exact initial requests and real pinned tokenizer checks for all100.<br><code>run</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2/runner.py) | 调度当前任务或一批字段的处理流程。<br>Generate failed42 first, then the remaining58, without any base comparison.<br><code>main</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Native recovery with one reserved terminal step and controller-owned fallback.<br><code>build</code>, <code>prepare</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>One writer and one bounded inference process with inherited shared GPU locks.<br><code>main</code>, <code>watch</code> |
| [support.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2/support.py) | 提供所在版本共享的路径、文件读写、摘要或模块加载函数。<br>Explicit paths and exclusive JSON output for the new evaluation only.<br><code>sha</code>, <code>put</code>, <code>load</code>, <code>native</code>, <code>verify</code> |
| [termination.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_first_20261025_r2/termination.py) | 决定一个回合能否按原生规则结束。<br>Controller-owned uncertain decisions, checked by the unchanged native finalizer.<br><code>finish</code> |

## research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2

| 文件 | 作用 |
| --- | --- |
| [full_policy.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/full_policy.py) | 规定完整验证阶段使用的数据与执行条件。<br>Fixed Val422 cohort and label-free inputs; no model or reference-label access.<br><code>digest</code>, <code>no_labels</code>, <code>prepare</code>, <code>summarize</code> |
| [gate.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/gate.py) | 核对当前状态是否满足进入下一阶段的条件。<br>Fixed first20: strictly greater than70% means at least15 real predictions.<br><code>assess</code> |
| [live_backend.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/live_backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Same SFT backend, only the finite422 call-accounting limit changes. |
| [preflight.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/preflight.py) | 在启动任务前检查必要条件及输入。<br>Actual full422 initial requests/tokenizer; no weights or GPU loaded.<br><code>run</code> |
| [prepare.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/prepare.py) | 准备本实验所需的字段、输入或运行目录。<br><code>main</code> |
| [runner.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/runner.py) | 调度当前任务或一批字段的处理流程。<br>Full422 N-only evaluation, once per fixed source, with exact native replay.<br><code>main</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Use the exact current termination program with only the metadata cohort changed.<br><code>build</code>, <code>prepare</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>Wait-free safe admission after100 settlement, one bounded full422 worker.<br><code>main</code>, <code>watch</code> |
| [support.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/support.py) | 提供所在版本共享的路径、文件读写、摘要或模块加载函数。<br>New full-validation paths; original N100 imports remain bound to their roots.<br><code>sha</code>, <code>put</code>, <code>load</code>, <code>native</code>, <code>verify</code>, <code>require_parent</code> |
| [termination.py](../../research/finance_rl_v1/experiments/dependencies/finance_program_termination_val422_20261025_r2/termination.py) | 决定一个回合能否按原生规则结束。<br>Exact imported current policy; no full-validation-specific decision changes. |

## research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3

| 文件 | 作用 |
| --- | --- |
| [attempt_supervisor.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/attempt_supervisor.py) | 监督实验进程的启动、结束和恢复。<br>One actual attempt; shared GPU locks, real timeout, immutable exit evidence.<br><code>read</code>, <code>main</code>, <code>watch</code> |
| [backend.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Original model engine, new sampled Planner and immutable reference weights.<br><code>ResourceFailure</code>, <code>make_backend</code>, <code>planner_turns</code> |
| [campaign_budget.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/campaign_budget.py) | 按本文件处理的资源类型计算、检查或分配预算。<br><code>remaining</code> |
| [checkpoint_store.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/checkpoint_store.py) | 持久化和读取训练或推理断点。<br>Exclusive complete optimizer boundaries with exact tensor/RNG recovery.<br><code>save</code>, <code>restore</code> |
| [dataflow.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/dataflow.py) | 记录真正执行过的步骤之间的数据依赖和输出版本。<br>Versioned executed data dependencies, separate from semantic usefulness.<br><code>leaves</code>, <code>VersionedFlow</code> |
| [episode_runtime.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/episode_runtime.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>One fixed64 exploration; at most two genuinely on-policy smoke updates.<br><code>grouped</code>, <code>assess</code>, <code>put_native</code>, <code>episode</code>, <code>main</code> |
| [execution_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/execution_contract.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Immutable admission, sampled-policy settings and exclusive monotone claims.<br><code>options</code>, <code>Claims</code>, <code>validate_group</code> |
| [full_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/full_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br><code>schedule</code>, <code>groups</code>, <code>gate</code>, <code>ensure_update_allowed</code> |
| [grpo_math.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/grpo_math.py) | 实现策略训练所需的概率、优势或梯度更新计算。<br>Shared sum-then-normalize advantages and reference scalar objective.<br><code>advantages</code>, <code>scalar_loss</code> |
| [migration_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/migration_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Explicit user-pause lineage and idempotent runtime configuration recovery.<br><code>publish_configuration</code>, <code>require_origin_pause</code>, <code>logical_destination</code>, <code>policy_for_attempt</code>, <code>verify_actual_restore</code> |
| [native_env.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/native_env.py) | 包装原生环境，记录实际调用、参数绑定及对外可见的输出。<br>Instance-local instrumentation of exact native bindings and publications.<br><code>Recorder</code>, <code>Environment</code> |
| [pilot_budget.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/pilot_budget.py) | 按本文件处理的资源类型计算、检查或分配预算。<br><code>limits</code> |
| [policy_math.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/policy_math.py) | 实现策略训练所需的概率、优势或梯度更新计算。<br>Differentiable action-only GRPO math, same completion token boundaries.<br><code>action_log_probs</code>, <code>token_objective</code>, <code>corrected_token_objective</code> |
| [policy_update.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/policy_update.py) | 实现策略训练所需的概率、优势或梯度更新计算。<br>One real on-policy optimizer update; whole episode advantages, action tokens.<br><code>update</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/preflight.py) | 在启动任务前检查必要条件及输入。<br>Real CPU tests, original target identity and tokenizer; never load model.<br><code>main</code> |
| [recovery.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/recovery.py) | 组织失败后的状态、可用信息与恢复策略。<br>Preserve every interrupted attempt; never silently delete or reuse stale rows.<br><code>require_hash</code>, <code>preserve_incomplete</code>, <code>next_action</code> |
| [resource_runtime.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/resource_runtime.py) | 管理本版本运行时的资源使用与配置。<br>Dynamic UUID admission; release only unused CUDA cache, preserve 2GiB guard.<br><code>candidates</code>, <code>recheck</code>, <code>cuda_snapshot</code>, <code>release_cache</code>, <code>resources</code>, <code>publish_reference</code> |
| [reward.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/reward.py) | 根据回合结果及该实验定义的过程信号计算奖励。<br>Three auditable episode rewards; labels are consumed only after rollout.<br><code>outcome</code>, <code>combine</code>, <code>QueryLedger</code> |
| [runner.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/runner.py) | 调度当前任务或一批字段的处理流程。<br>All48 current-policy sweep with audited episode reuse and checkpoint migration.<br><code>read</code>, <code>preserve</code>, <code>main</code> |
| [support.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/support.py) | 提供所在版本共享的路径、文件读写、摘要或模块加载函数。<br>New experiment paths; previous runtime and checkpoints are read-only.<br><code>raw</code>, <code>digest</code>, <code>sha</code>, <code>put</code>, <code>load</code>, <code>native</code> |

## research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests

| 文件 | 作用 |
| --- | --- |
| [test_cache_reclaim.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_cache_reclaim.py) | 回归测试，检查 cache reclaim 的行为。<br><code>only_unused_cache_is_released</code>, <code>no_cache_clear_when_all_memory_in_use_and_sufficient_free</code> |
| [test_checkpoint.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_checkpoint.py) | 回归测试，检查 checkpoint 的行为。<br><code>actual_weights_optimizer_rng_roundtrip_and_tamper</code> |
| [test_execution.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_execution.py) | 回归测试，检查 execution 的行为。<br><code>exact_bounded_planner_sampling_and_greedy_skills</code>, <code>claims_monotone_and_absolute_budget_not_reset</code>, <code>bad_group_incomplete_or_cross_version_rejected</code> |
| [test_full_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_full_contract.py) | 回归测试，检查 full contract 的行为。<br><code>actual_seventh_optimizer_refused_before_forward</code>, <code>all48_fixed_unique_six_batches</code>, <code>eval_overlap_refused</code>, <code>single_mixed_group_is_real_signal</code>, <code>all_equal_groups_have_no_fake_advantage</code>, <code>stale_policy_refused</code> |
| [test_migration_resume.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_migration_resume.py) | 回归测试，检查 migration resume 的行为。<br><code>reuses_equal_checkpoint_configuration_without_overwrite</code>, <code>configuration_change_is_rejected</code>, <code>first_configuration_is_exclusive</code>, <code>explicit_pause_is_accepted_with_original_nonzero_exits</code>, <code>fake_success_cannot_be_used_as_pause_evidence</code>, <code>destination_keeps_exact_host_lineage</code> |
| [test_nightwatch_recovery.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_nightwatch_recovery.py) | 回归测试，检查 nightwatch recovery 的行为。<br><code>dynamic_three_cards_use_free_memory_and_exact_uuid</code>, <code>unknown_uuid_not_used</code>, <code>completed_episode_is_reused_without_relocating</code>, <code>partial_episode_is_preserved_not_deleted</code>, <code>completed_episode_sha_tamper_refused</code>, <code>live_attempt_never_relaunched</code> |
| [test_policy.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_policy.py) | 回归测试，检查 policy 的行为。<br><code>exact_completion_shift_and_eos</code>, <code>external_tokens_have_zero_gradient_and_clipping</code>, <code>real_torch_update_and_frozen_reference</code>, <code>no_prompt_truncation_or_empty_action</code> |
| [test_probability_correction.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_probability_correction.py) | 回归测试，检查 probability correction 的行为。<br><code>same_old_actor_ratio_one_despite_sampler_numeric_difference</code>, <code>importance_correction_detached_upper_capped_and_external_masked</code>, <code>clipping_uses_training_old_policy_and_keeps_kl</code>, <code>nonfinite_evidence_rejected</code>, <code>repair_claims_carry_original_spent_budget</code> |
| [test_rewards.py](../../research/finance_rl_v1/experiments/finance_program_grpo_full_migrated_20261027_r3/tests/test_rewards.py) | 回归测试，检查 rewards 的行为。<br><code>joint_outcome_requires_native_legal_prediction</code>, <code>wrong_long_chain_has_no_gated_dependency_bonus</code>, <code>fixed_budget_and_invalid_counts_validated</code>, <code>first_missing_query_is_not_invalid</code>, <code>obtained_repeat_and_transient_retry</code>, <code>actual_versioned_dataflow_and_invalidation</code> |

## research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4

| 文件 | 作用 |
| --- | --- |
| [candidate_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/candidate_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Verify the accepted actor checkpoint before enabling GRPO-only inference.<br><code>load_checkpoint</code>, <code>apply_checkpoint</code> |
| [full_policy.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/full_policy.py) | 规定完整验证阶段使用的数据与执行条件。<br>Fixed Val422 cohort and label-free inputs; no model or reference-label access.<br><code>digest</code>, <code>no_labels</code>, <code>prepare</code>, <code>summarize</code> |
| [gate.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/gate.py) | 核对当前状态是否满足进入下一阶段的条件。<br>Fixed first20: strictly greater than70% means at least15 real predictions.<br><code>assess</code> |
| [live_backend.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/live_backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Historical greedy inference with the accepted GRPO actor and base-only Skills.<br><code>EvaluationBackend</code> |
| [preflight.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/preflight.py) | 在启动任务前检查必要条件及输入。<br>Actual full422 initial requests/tokenizer; no weights or GPU loaded.<br><code>run</code> |
| [process_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/process_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br><code>is_training_writer</code> |
| [resource_runtime.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/resource_runtime.py) | 管理本版本运行时的资源使用与配置。<br>Dynamic UUID admission; release only unused CUDA cache, preserve 2GiB guard.<br><code>candidates</code>, <code>recheck</code>, <code>cuda_snapshot</code>, <code>release_cache</code>, <code>resources</code>, <code>publish_reference</code> |
| [runner.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/runner.py) | 调度当前任务或一批字段的处理流程。<br>Full422 N-only evaluation, once per fixed source, with exact native replay.<br><code>main</code> |
| [runtime.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>Use the exact current termination program with only the metadata cohort changed.<br><code>build</code>, <code>prepare</code> |
| [supervisor.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/supervisor.py) | 监督实验进程的启动、结束和恢复。<br>One paired evaluation after audited parent exits, within the nightwatch cap.<br><code>parent_ready</code>, <code>main</code>, <code>watch</code> |
| [support.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/support.py) | 提供所在版本共享的路径、文件读写、摘要或模块加载函数。<br>New experiment paths; previous runtime and checkpoints are read-only.<br><code>raw</code>, <code>digest</code>, <code>sha</code>, <code>put</code>, <code>load</code>, <code>native</code> |
| [termination.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/termination.py) | 决定一个回合能否按原生规则结束。<br>Exact imported current policy; no full-validation-specific decision changes. |
| [test_candidate_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/test_candidate_contract.py) | 回归测试，检查 candidate contract 的行为。<br><code>valid_checkpoint_and_real_tensor_copy</code>, <code>mismatched_sha_or_reference_rejected</code>, <code>wrong_tensor_names_rejected_before_copy</code> |
| [test_cohort_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/test_cohort_contract.py) | 回归测试，检查 cohort contract 的行为。<br><code>original_422_unique_and_only_n_arm</code>, <code>public_metadata_contains_no_labels</code>, <code>label_in_public_metadata_is_rejected</code> |
| [test_eval_admission.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/test_eval_admission.py) | 回归测试，检查 eval admission 的行为。<br><code>evaluation_keeps_identity_checks_but_forbids_optimizer</code>, <code>preflight_uses_zero_update_evaluation_admission</code> |
| [test_process_contract.py](../../research/finance_rl_v1/experiments/finance_program_grpo_val422_20261028_r4/test_process_contract.py) | 回归测试，检查 process contract 的行为。<br><code>shared_python_interpreter_is_not_a_training_writer</code> |

## research/finance_rl_v1

| 文件 | 作用 |
| --- | --- |
| [verify_publication.py](../../research/finance_rl_v1/verify_publication.py) | 校验本版本的运行记录、发布文件或模型训练证据。<br>Check publication integrity and run the portable original CPU contract tests.<br><code>main</code> |
