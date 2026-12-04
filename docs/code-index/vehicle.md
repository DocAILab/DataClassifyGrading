# 车辆域实验

[返回逐文件索引](README.md) · 本页共 77 个文件。

## research/vehicle_program_v1/code

| 文件 | 作用 |
| --- | --- |
| [Night-Control.ps1](../../research/vehicle_program_v1/code/Night-Control.ps1) | 从 PowerShell 管理无人值守的车辆评估。 |
| [api_backend.py](../../research/vehicle_program_v1/code/api_backend.py) | 负责所在阶段的托管模型 API 接入、检查或评估调度。<br>Bounded text-only hosted Qwen3.5-9B inference; credentials never enter artifacts.<br><code>APIError</code>, <code>APIBudgetExceeded</code>, <code>default_config</code>, <code>load_config</code>, <code>api_identity</code>, <code>api_generation</code> |
| [api_check.py](../../research/vehicle_program_v1/code/api_check.py) | 检查 API 输入的分词或在指定模式下发起合成验证请求。<br>Offline reference-tokenizer check; --live explicitly performs two synthetic API requests.<br><code>synthetic_messages</code>, <code>check</code> |
| [api_discover.py](../../research/vehicle_program_v1/code/api_discover.py) | 列出服务端可用模型，供选择具体推理模型。<br>Read the authenticated SiliconFlow model list; no generation or private sample upload.<br><code>discover</code> |
| [api_offline_audit.py](../../research/vehicle_program_v1/code/api_offline_audit.py) | 用本地分词器和记录的轨迹检查 API 评估准备。<br>Audit API preparation with local tokenizer and scripted Val traces; never opens a network.<br><code>audit</code> |
| [api_parallel.py](../../research/vehicle_program_v1/code/api_parallel.py) | 并行处理独立字段，多个请求共享 token、调用与金额预算。<br>Concurrent independent sources with one durable token, request and money ledger.<br><code>scheduler_config</code>, <code>validate_scheduler</code>, <code>SharedBudget</code>, <code>source_receipt</code>, <code>run_parallel</code> |
| [api_prepare.py](../../research/vehicle_program_v1/code/api_prepare.py) | 准备车辆域的本地评估包和无凭据的 API 配置。<br>Prepare a new immutable vehicle package and key-free API profile, without network access.<br><code>main</code> |
| [artifacts.py](../../research/vehicle_program_v1/code/artifacts.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Local immutable artifacts; no model, network or label access on import.<br><code>read</code>, <code>sha</code>, <code>fingerprint</code>, <code>require_private_output</code>, <code>put</code>, <code>code_inventory</code> |
| [backends.py](../../research/vehicle_program_v1/code/backends.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Scripted CPU fixture and opt-in offline local base model; no adapters.<br><code>ScriptedBackend</code>, <code>local_backend</code> |
| [bundle.py](../../research/vehicle_program_v1/code/bundle.py) | 整理并封装当前实验的交付文件，供复核、移交或执行。<br>Build a controlled inference-only archive; evaluator gold stays local.<br><code>bundle</code> |
| [night_ops.py](../../research/vehicle_program_v1/code/night_ops.py) | 准备、启动、恢复或监管长时间无人值守的评估任务。<br>Offline preflight, compact progress, graceful stop and explicit resume checks.<br><code>supervisor_alive</code>, <code>preflight</code>, <code>main</code> |
| [night_prepare.py](../../research/vehicle_program_v1/code/night_prepare.py) | 准备、启动、恢复或监管长时间无人值守的评估任务。<br>Prepare an offline night plan, preserving all pilot receipts and their charges.<br><code>prepare_night</code> |
| [night_resume.py](../../research/vehicle_program_v1/code/night_resume.py) | 准备、启动、恢复或监管长时间无人值守的评估任务。<br>Fail-closed reconciliation of night HTTP evidence before any resumed network access.<br><code>finite_number</code>, <code>effective_cooldown</code>, <code>validate_resume_ledger</code> |
| [night_runner.py](../../research/vehicle_program_v1/code/night_runner.py) | 准备、启动、恢复或监管长时间无人值守的评估任务。<br>Unattended, bounded evaluation; preserve old failures and never reroll requests.<br><code>NightBudget</code>, <code>validate_plan</code>, <code>public_status</code>, <code>run_night</code> |
| [night_supervisor.py](../../research/vehicle_program_v1/code/night_supervisor.py) | 准备、启动、恢复或监管长时间无人值守的评估任务。<br>Independent task host: sleep inhibition, owned worker, bounded wall time, final audit.<br><code>keep_awake</code>, <code>on_ac_power</code>, <code>owned_worker</code>, <code>supervise</code> |
| [prepare.py](../../research/vehicle_program_v1/code/prepare.py) | 准备本实验所需的字段、输入或运行目录。<br>Freeze the vehicle Val study and mechanically isolate evaluator-only labels.<br><code>project</code>, <code>registry_from</code>, <code>gold_for</code>, <code>prepare</code> |
| [replay.py](../../research/vehicle_program_v1/code/replay.py) | 使用保存的输入和输出复演历史执行过程。<br>Replay completed traces against saved messages and responses without a model.<br><code>replay</code> |
| [runner.py](../../research/vehicle_program_v1/code/runner.py) | 调度当前任务或一批字段的处理流程。<br>Full Val inference, durable per-source receipts, identity-checked crash recovery.<br><code>exclusive_run</code>, <code>members</code>, <code>read_receipts</code>, <code>Recorder</code>, <code>environment</code>, <code>run</code> |
| [score.py](../../research/vehicle_program_v1/code/score.py) | 读取所在实验的预测或执行记录，对齐参考值并计算指标。<br>Evaluator-only label access; missing/failed sources stay in the full denominator.<br><code>macro</code>, <code>score_traces</code>, <code>score_run</code> |

## research/vehicle_program_v1/code/tests

| 文件 | 作用 |
| --- | --- |
| [test_api.py](../../research/vehicle_program_v1/code/tests/test_api.py) | 回归测试，检查 api 的行为。<br><code>no_key_in_profile_identity_and_wrong_model_or_host_refused</code>, <code>contract_sent_to_same_9b_without_json_mode_or_gold</code>, <code>overlong_reference_context_prevents_any_http</code>, <code>durable_unknown_attempt_is_counted_and_never_retried</code>, <code>actual_http_error_body_is_not_propagated</code>, <code>redirect_does_not_forward_bearer</code> |
| [test_night.py](../../research/vehicle_program_v1/code/tests/test_night.py) | 回归测试，检查 night 的行为。<br><code>preserve_seed_errors_continue_fresh_sources_and_replay</code>, <code>one_transport_failure_is_not_retried_and_new_sources_continue</code>, <code>three_consecutive_source_errors_trip_circuit</code>, <code>auth_error_stops_all_new_requests</code>, <code>stop_marker_blocks_http_and_retains_pending_sources</code>, <code>money_cap_includes_carried_pilot_spend</code> |
| [test_night_recovery.py](../../research/vehicle_program_v1/code/tests/test_night_recovery.py) | 回归测试，检查 night recovery 的行为。<br>Adversarial recovery and admission tests: no real HTTP or credentials.<br><code>missing_ledger_rejected_without_recreating_or_requesting</code>, <code>resume_without_existing_run_never_initializes</code>, <code>rollback_hash_usage_charge_and_origin_corruption_rejected</code>, <code>normal_resume_preserves_cost_origin_and_receipt</code>, <code>expired_resume_rejected_before_supervisor_network_or_worker</code>, <code>cooldown_added_during_tpm_wait_is_honored</code> |
| [test_parallel.py](../../research/vehicle_program_v1/code/tests/test_parallel.py) | 回归测试，检查 parallel 的行为。<br><code>sliding_token_window_uses_request_size_and_survives_restart</code>, <code>success_releases_money_reservation_but_unknown_retains_it</code>, <code>concurrent_money_reservations_cannot_overspend</code>, <code>error_stops_all_workers_without_retry_and_keeps_reserve</code>, <code>provider_token_estimate_excess_halts</code>, <code>parallel_requests_equal_serial_and_resume_replays_without_gold</code> |
| [test_vehicle.py](../../research/vehicle_program_v1/code/tests/test_vehicle.py) | 回归测试，检查 vehicle 的行为。<br><code>one_to_many_registry_and_gold</code>, <code>gold_sentinel_does_not_change_actual_requests</code>, <code>metadata_lookup_does_not_invent_table_context</code>, <code>unknown_program_is_bounded_and_not_autofinalized</code>, <code>run_does_not_open_gold</code>, <code>resume_reuses_exact_artifacts_and_does_not_initialize_when_done</code> |

## research/vehicle_program_v1/code/upstream/backend

| 文件 | 作用 |
| --- | --- |
| [download_model.py](../../research/vehicle_program_v1/code/upstream/backend/download_model.py) | 下载并检查固定版本的模型文件。<br>Pinned, token-free official checkpoint download; never executes remote code.<br><code>write_json</code>, <code>sha256</code>, <code>allowed</code>, <code>validate_identity</code>, <code>download_model</code>, <code>verify_model</code> |
| [local_smoke.py](../../research/vehicle_program_v1/code/upstream/backend/local_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Three unlabelled bounded engineering smokes through the frozen Program core.<br><code>generation_metadata</code>, <code>ContextBudgetExceeded</code>, <code>reserve_run</code>, <code>smoke_inputs</code>, <code>generation_options</code>, <code>encode_messages</code> |

## research/vehicle_program_v1/code/upstream/runtime/program_loop

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/__init__.py) | 初始化 Python 包。<br>Public CPU-safe Program orchestration entry point. |
| [__main__.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/__main__.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br><code>from cli</code> |
| [_vendor.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/_vendor.py) | 定位或复制指定版本的执行依赖，为实验提供一致的运行环境。<br>Locate the immutable local snapshot without requiring model libraries. |
| [catalog_context.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/catalog_context.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Complete P14 contracts and snapshots containing only acquired public state.<br><code>skill_library</code>, <code>pack_library</code>, <code>unpack_library</code>, <code>public_state</code> |
| [cli.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/cli.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br>Local scripted demo, or optional generation from an existing local model.<br><code>scripted_generate</code>, <code>local_generate</code>, <code>main</code> |
| [contracts.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Run limits and JSON trace; the accepted Program is immutable.<br><code>json_snapshot</code>, <code>ProgramConfig</code>, <code>ProgramTrace</code> |
| [controller.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/controller.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Bounded outer feedback loop; no Planner calls within a Program.<br><code>ProgramController</code>, <code>build_program_controller</code> |
| [execution.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/execution.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Thin bridge to real frozen binding, executor, publication and terminal guards.<br><code>ExecutionBridge</code> |
| [failure_policy.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/failure_policy.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Run-local comparison failure facts and limits; never execute a retry.<br><code>content_sha256</code>, <code>raw_sha256</code>, <code>ComparisonFailureLedger</code> |
| [planner.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/planner.py) | 生成供控制器执行的步骤或完整程序。<br>Generate one whole Program per outer attempt.<br><code>planner_messages</code> |
| [planning_contracts.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/planning_contracts.py) | 规定后续规划步骤允许依赖的信息和输出。<br>Value-free planning guidance from catalog contracts and shared static rules.<br><code>planning_contract</code> |
| [prompt_encoding.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/prompt_encoding.py) | 处理模型实际接收的消息、候选或响应格式。<br>Lossless repeated-observation references, not execution/state references.<br><code>pack_prompt</code>, <code>unpack_prompt</code> |
| [recovery_context.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/recovery_context.py) | 组织失败后的状态、可用信息与恢复策略。<br>Summarize actual outer-loop observations without proposing or executing steps.<br><code>recovery_context</code> |
| [rejection_context.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/rejection_context.py) | 记录被拒执行的计划及原因，为后续规划提供上下文。<br>Read-only summary of unexecuted model intent; never execution evidence.<br><code>rejected_program_summary</code> |
| [validation.py](../../research/vehicle_program_v1/code/upstream/runtime/program_loop/validation.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Validate possible dependencies, never pretend a future retrieval succeeded.<br><code>canonical_reference</code>, <code>explicit_value_policy</code>, <code>possible_outputs</code>, <code>advance_available</code>, <code>parse_program</code> |

## research/vehicle_program_v1/code/upstream/runtime

| 文件 | 作用 |
| --- | --- |
| [runtime_identity.py](../../research/vehicle_program_v1/code/upstream/runtime/runtime_identity.py) | 保存或核对当前版本及对象的身份信息，以便复现。<br>Exclusive core/test byte identity for this explicit protocol variant.<br><code>sha</code>, <code>identity</code>, <code>verify</code> |

## research/vehicle_program_v1/code/upstream/runtime/tests

| 文件 | 作用 |
| --- | --- |
| [test_grounding.py](../../research/vehicle_program_v1/code/upstream/runtime/tests/test_grounding.py) | 回归测试，检查 grounding 的行为。<br><code>exact_observed_description_passes_without_mutation</code>, <code>unknown_only_when_no_observed_description</code>, <code>fabricated_or_extra_claims_rejected</code>, <code>unobtained_context_cannot_support_description</code>, <code>string_or_incomplete_object_rejected</code> |
| [test_integration.py](../../research/vehicle_program_v1/code/upstream/runtime/tests/test_integration.py) | 回归测试，检查 integration 的行为。<br><code>real_controller_publishes_grounded_value_and_terminates</code>, <code>no_hidden_retrieval_before_acquisition</code>, <code>unsupported_output_fails_without_autofinalize</code> |

## research/vehicle_program_v1/code/upstream/runtime/vendor

| 文件 | 作用 |
| --- | --- |
| [common.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Pure helpers for an isolated, assistant-only semantic-Skill SFT pilot.<br><code>sha256</code>, <code>read_json</code>, <code>read_jsonl</code>, <code>write_json</code>, <code>fingerprint</code>, <code>validate_completed_adapter</code> |
| [comparison_output.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/comparison_output.py) | 解析并校验候选比较响应的结构。<br>Strict compact comparison wire parser; no registry, backend, or state access.<br><code>ComparisonOutputError</code>, <code>parse_comparison_output</code> |
| [evidence_roles.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/evidence_roles.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Source roles and a copied Top1-only comparison explanation projection.<br><code>acquired_source</code>, <code>evidence_roles</code>, <code>project_top1_evidence</code> |
| [grounded_semantics.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/grounded_semantics.py) | 将输出值与已取得的原文核对，检查抽取结果的格式和依据。<br>Versioned extractive grounding, not an automatic semantic-truth judge.<br><code>validate_value</code>, <code>valid_shape</code>, <code>make_messages</code>, <code>validate_observation</code> |
| [pool_availability.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/pool_availability.py) | 记录或索引当前允许使用的证据和查询结果。<br>Record-local query evidence. Never accesses the private metadata lookup.<br><code>initialize</code>, <code>status</code>, <code>target_name</code>, <code>targets</code>, <code>blocked</code>, <code>observe</code> |
| [pool_bindings.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/pool_bindings.py) | 将已观测的值绑定到下一次工具调用的参数。<br>Controller-owned argument transport; no semantic or execution decisions.<br><code>strict_equal</code>, <code>bind_call</code> |
| [pool_catalog.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/pool_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Frozen P14/F66 interfaces and one-time separate contract installation.<br><code>pool_catalog</code>, <code>purpose</code>, <code>install_contracts</code> |
| [pool_metadata.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/pool_metadata.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Private-identity, label-free access to one canonical Val metadata source.<br><code>present</code>, <code>PoolMetadata</code> |
| [pool_runtime.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/pool_runtime.py) | 管理候选工具、元数据访问及原生语义执行。<br>Common dynamic controller, scoped metadata paths and native semantic execution.<br><code>valid_evidence_value</code>, <code>validated_evidence_values</code>, <code>acquired_raw</code>, <code>assemble_pool_evidence</code>, <code>pool_final_evidence</code>, <code>publish_state</code> |

## research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/__init__.py) | 初始化 Python 包。<br>agent: 数据分类分级智能体核心（schemas / taxonomy / prompts）。 |

## research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/__init__.py) | 初始化 Python 包。<br>Static and dynamic DSL orchestration contracts and CPU test runtime. |
| [agent_loop.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/agent_loop.py) | 在预算内反复读取观测、选择一次工具调用、执行并记录状态，直到终止。<br>Observation-driven, bounded orchestration for one Tool Call per turn.<br><code>ActionError</code>, <code>EarlyStopError</code>, <code>LoopConfig</code>, <code>LoopEvent</code>, <code>LoopState</code>, <code>PolicyDecision</code> |
| [artifact_projection.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/artifact_projection.py) | 将运行过程中的轨迹转成可持久化的实验记录。<br>Project in-memory Agent Loop traces into label-isolated run artifacts.<br><code>project_trace</code> |
| [catalog.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>First-version Skill catalog used by the local planner/validator.<br><code>SkillSpec</code>, <code>default_catalog</code>, <code>dynamic_loop_catalog</code> |
| [category_catalog.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/category_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Frozen Registry views with a strict label-only Top-K information boundary.<br><code>CategoryCatalog</code> |
| [contracts.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>JSON-compatible contracts for the DSL orchestration layer.<br><code>MetadataRecord</code>, <code>ToolCall</code>, <code>Program</code>, <code>StandardEntry</code> |
| [metadata_lookup.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/metadata_lookup.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Label-isolated lookup of real field metadata for an explicit DSL call.<br><code>FieldMetadataLookup</code> |
| [metrics.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/metrics.py) | 汇总预测指标并比较联合正确等任务结果。<br>Auditable metrics for local Program execution traces.<br><code>summarize_trace</code>, <code>summarize_traces</code> |
| [model_skill_executor.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/model_skill_executor.py) | 将模型生成接入具体 Skill，取得可交还给控制器的输出。<br>Model-independent adapters for policy generation and semantic Skill execution.<br><code>SkillExecutionError</code>, <code>metadata_availability_handler</code>, <code>make_standard_search_handler</code>, <code>make_field_metadata_handler</code>, <code>make_table_fields_handler</code>, <code>parse_skill_observation</code> |
| [planner.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/planner.py) | 生成供控制器执行的步骤或完整程序。<br>Prompt construction and model-independent Program planning adapters.<br><code>PlannerError</code>, <code>PlannerResult</code>, <code>build_planner_messages</code>, <code>parse_program_response</code>, <code>PromptPlanner</code>, <code>TransformersTextGenerator</code> |
| [retrieval.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/retrieval.py) | 根据当前请求检索类别候选并验证返回结果。<br>Auditable Top-K retrieval backends for frozen standard registries.<br><code>RetrievalError</code>, <code>RetrievalResult</code>, <code>format_retrieval_query</code>, <code>validate_ranked_candidates</code>, <code>LexicalRetriever</code>, <code>CatalogModelRetriever</code> |
| [runtime.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>CPU-only deterministic indexes and a mock Skill executor.<br><code>KnowledgeBase</code>, <code>Observation</code>, <code>ExecutionTrace</code>, <code>MockSkillExecutor</code>, <code>execute_program</code> |
| [skill_loader.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/skill_loader.py) | 加载每个 Skill 的规范并检查定义格式。<br>Strict loader for one Markdown contract per orchestration Skill.<br><code>SkillContractError</code>, <code>SkillContract</code>, <code>SkillLoader</code> |
| [table_field_lookup.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/table_field_lookup.py) | 定义或执行按表、字段查询元数据的工具调用。<br>Label-isolated, bounded lookup of neighboring fields in one real table.<br><code>TableFieldLookup</code> |
| [topk_selection.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/topk_selection.py) | 从已有候选或结果中进行比较和选择。<br>Label-free, deterministic balanced presentation and exact vote aggregation.<br><code>balanced_options</code>, <code>ranking_scores</code>, <code>aggregate_rankings</code> |
| [validator.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/agent/orchestration/validator.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Static validation for planner-produced Programs.<br><code>ValidationIssue</code>, <code>resolve_reference</code>, <code>validate_program</code>, <code>assert_valid_program</code> |

## research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/script/orchestration

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/script/orchestration/__init__.py) | 标记该目录为可导入的 Python 包。<br>CPU-only helpers for exercising orchestration contracts locally. |
| [run_agent_loop_batch.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/runtime/code/script/orchestration/run_agent_loop_batch.py) | 调度当前任务或一批字段的处理流程。<br>Run and evaluate CPU-scripted dynamic Agent Loops without loading a model.<br><code>ArtifactPaths</code>, <code>select_pilot_rows</code>, <code>pending_rows_for_resume</code>, <code>load_experiment_variants</code>, <code>build_model_controller</code>, <code>build_run_manifest</code> |

## research/vehicle_program_v1/code/upstream/runtime/vendor

| 文件 | 作用 |
| --- | --- |
| [study.py](../../research/vehicle_program_v1/code/upstream/runtime/vendor/study.py) | 定义实验研究使用的样本、版本或指标。<br>Frozen full-pool study identity and independently reconstructible metrics.<br><code>load_config</code>, <code>select_cohorts</code>, <code>adapter_route</code>, <code>execution_files</code>, <code>freeze_study</code>, <code>check_study</code> |

## research/vehicle_program_v1/code

| 文件 | 作用 |
| --- | --- |
| [vendor_snapshot.py](../../research/vehicle_program_v1/code/vendor_snapshot.py) | 定位或复制指定版本的执行依赖，为实验提供一致的运行环境。<br>Copy a clean pinned local research runtime, without network or data contents.<br><code>vendor</code> |

## research/vehicle_program_v1/publication_tests

| 文件 | 作用 |
| --- | --- |
| [test_publication.py](../../research/vehicle_program_v1/publication_tests/test_publication.py) | 回归测试，检查 publication 的行为。<br><code>no_free_text_or_dynamic_keys_escape</code>, <code>rejected_attempt_and_failure_preserved_without_raw_text</code>, <code>unknown_status_stop_and_budget_strings_are_not_published</code>, <code>released_rows_and_metrics_agree</code>, <code>publication_code_has_only_declared_differences</code> |

## research/vehicle_program_v1/tools

| 文件 | 作用 |
| --- | --- |
| [redact_trajectories.py](../../research/vehicle_program_v1/tools/redact_trajectories.py) | 从待交付的轨迹中移除需脱敏的内容。<br>Allowlisted lossy projection; not a training set or full replay artifact.<br><code>public_trace</code> |
| [verify_release.py](../../research/vehicle_program_v1/tools/verify_release.py) | 校验本版本的运行记录、发布文件或模型训练证据。<br>Verify public artifact bytes and completion counts; no model or private data.<br><code>verify</code> |
