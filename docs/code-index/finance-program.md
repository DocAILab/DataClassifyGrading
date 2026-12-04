# 金融程序、基线与评估

[返回逐文件索引](README.md) · 本页共 94 个文件。

## research/finance_program_v1/evaluation

| 文件 | 作用 |
| --- | --- |
| [archive.py](../../research/finance_program_v1/evaluation/archive.py) | 整理并封装当前实验的交付文件，供复核、移交或执行。<br>After writer exit, snapshot all frozen code, logs, inputs, calls, routes and traces.<br><code>main</code> |
| [backend.py](../../research/finance_program_v1/evaluation/backend.py) | 封装模型调用，使上层流程可以用统一入口取得响应。<br>Full-context frozen local generation with measured Planner-only LoRA routing.<br><code>layer_state</code>, <code>RoutedBackend</code> |
| [evaluate.py](../../research/finance_program_v1/evaluation/evaluate.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。<br>One pair per source, real frozen F66 execution; no labels or scoring.<br><code>main</code> |
| [gate.py](../../research/finance_program_v1/evaluation/gate.py) | 核对当前状态是否满足进入下一阶段的条件。<br>Pure fail-closed evaluation authorization and routing gates.<br><code>training_ready</code>, <code>enabled_for</code>, <code>validate_ids</code>, <code>eos_options</code>, <code>validate_adapter_files</code>, <code>validate_lora_inventory</code> |
| [io_utils.py](../../research/finance_program_v1/evaluation/io_utils.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Exclusive artifact writes; byte identity and runtime import bootstrap.<br><code>sha</code>, <code>read</code>, <code>put</code>, <code>verify</code> |

## research/finance_program_v1/evaluation/legacy

| 文件 | 作用 |
| --- | --- |
| [download_model.py](../../research/finance_program_v1/evaluation/legacy/download_model.py) | 下载并检查固定版本的模型文件。<br>Pinned, token-free official checkpoint download; never executes remote code.<br><code>write_json</code>, <code>sha256</code>, <code>allowed</code>, <code>validate_identity</code>, <code>download_model</code>, <code>verify_model</code> |
| [local_smoke.py](../../research/finance_program_v1/evaluation/legacy/local_smoke.py) | 运行当前阶段的小规模验证，记录能否正常完成。<br>Three unlabelled bounded engineering smokes through the frozen Program core.<br><code>generation_metadata</code>, <code>ContextBudgetExceeded</code>, <code>reserve_run</code>, <code>smoke_inputs</code>, <code>generation_options</code>, <code>encode_messages</code> |

## research/finance_program_v1/evaluation/legacy/tools

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_program_v1/evaluation/legacy/tools/__init__.py) | 标记该目录为可导入的 Python 包。<br>Historical SHA-inventory helpers; private execution assets are not included. |
| [freeze_revision.py](../../research/finance_program_v1/evaluation/legacy/tools/freeze_revision.py) | 保存或核对当前版本及对象的身份信息，以便复现。<br>Pure SHA inventories. No model acceptance, transport, launch, or approval.<br><code>sha</code>, <code>signature</code>, <code>safe_path</code>, <code>inventory</code>, <code>source_names</code>, <code>manifests</code> |

## research/finance_program_v1/evaluation

| 文件 | 作用 |
| --- | --- |
| [metrics.py](../../research/finance_program_v1/evaluation/metrics.py) | 汇总预测指标并比较联合正确等任务结果。<br>Post-run local-only labels; all failures retain the fixed denominator.<br><code>macro</code>, <code>score</code>, <code>paired</code> |
| [replay.py](../../research/finance_program_v1/evaluation/replay.py) | 使用保存的输入和输出复演历史执行过程。<br>Independent recorded-I/O replay; never loads a GPU or a model.<br><code>validate_record</code>, <code>Recorded</code>, <code>audit_run</code>, <code>main</code> |

## research/finance_program_v1/evaluation/runtime/program_loop

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_program_v1/evaluation/runtime/program_loop/__init__.py) | 初始化 Python 包。<br>Public CPU-safe Program orchestration entry point. |
| [__main__.py](../../research/finance_program_v1/evaluation/runtime/program_loop/__main__.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br><code>from cli</code> |
| [_vendor.py](../../research/finance_program_v1/evaluation/runtime/program_loop/_vendor.py) | 定位或复制指定版本的执行依赖，为实验提供一致的运行环境。<br>Locate the immutable local snapshot without requiring model libraries. |
| [catalog_context.py](../../research/finance_program_v1/evaluation/runtime/program_loop/catalog_context.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Complete P14 contracts and snapshots containing only acquired public state.<br><code>skill_library</code>, <code>pack_library</code>, <code>unpack_library</code>, <code>public_state</code> |
| [cli.py](../../research/finance_program_v1/evaluation/runtime/program_loop/cli.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br>Local scripted demo, or optional generation from an existing local model.<br><code>scripted_generate</code>, <code>local_generate</code>, <code>main</code> |
| [contracts.py](../../research/finance_program_v1/evaluation/runtime/program_loop/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Run limits and JSON trace; the accepted Program is immutable.<br><code>json_snapshot</code>, <code>ProgramConfig</code>, <code>ProgramTrace</code> |
| [controller.py](../../research/finance_program_v1/evaluation/runtime/program_loop/controller.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Bounded outer feedback loop; no Planner calls within a Program.<br><code>ProgramController</code>, <code>build_program_controller</code> |
| [execution.py](../../research/finance_program_v1/evaluation/runtime/program_loop/execution.py) | 协调本版本的执行步骤，将请求、工具观测和终止状态传给下游。<br>Thin bridge to real frozen binding, executor, publication and terminal guards.<br><code>ExecutionBridge</code> |
| [failure_policy.py](../../research/finance_program_v1/evaluation/runtime/program_loop/failure_policy.py) | 记录失败信息，决定如何将反馈提供给当前执行或恢复步骤。<br>Run-local comparison failure facts and limits; never execute a retry.<br><code>content_sha256</code>, <code>raw_sha256</code>, <code>ComparisonFailureLedger</code> |
| [planner.py](../../research/finance_program_v1/evaluation/runtime/program_loop/planner.py) | 生成供控制器执行的步骤或完整程序。<br>Generate one whole Program per outer attempt.<br><code>planner_messages</code> |
| [planning_contracts.py](../../research/finance_program_v1/evaluation/runtime/program_loop/planning_contracts.py) | 规定后续规划步骤允许依赖的信息和输出。<br>Value-free planning guidance from catalog contracts and shared static rules.<br><code>planning_contract</code> |
| [prompt_encoding.py](../../research/finance_program_v1/evaluation/runtime/program_loop/prompt_encoding.py) | 处理模型实际接收的消息、候选或响应格式。<br>Lossless repeated-observation references, not execution/state references.<br><code>pack_prompt</code>, <code>unpack_prompt</code> |
| [recovery_context.py](../../research/finance_program_v1/evaluation/runtime/program_loop/recovery_context.py) | 组织失败后的状态、可用信息与恢复策略。<br>Summarize actual outer-loop observations without proposing or executing steps.<br><code>recovery_context</code> |
| [rejection_context.py](../../research/finance_program_v1/evaluation/runtime/program_loop/rejection_context.py) | 记录被拒执行的计划及原因，为后续规划提供上下文。<br>Read-only summary of unexecuted model intent; never execution evidence.<br><code>rejected_program_summary</code> |
| [validation.py](../../research/finance_program_v1/evaluation/runtime/program_loop/validation.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Validate possible dependencies, never pretend a future retrieval succeeded.<br><code>canonical_reference</code>, <code>explicit_value_policy</code>, <code>possible_outputs</code>, <code>advance_available</code>, <code>parse_program</code> |

## research/finance_program_v1/evaluation/runtime

| 文件 | 作用 |
| --- | --- |
| [runtime_identity.py](../../research/finance_program_v1/evaluation/runtime/runtime_identity.py) | 保存或核对当前版本及对象的身份信息，以便复现。<br>Exclusive core/test byte identity for this explicit protocol variant.<br><code>sha</code>, <code>identity</code>, <code>verify</code> |

## research/finance_program_v1/evaluation/runtime/tests

| 文件 | 作用 |
| --- | --- |
| [test_grounding.py](../../research/finance_program_v1/evaluation/runtime/tests/test_grounding.py) | 回归测试，检查 grounding 的行为。<br><code>exact_observed_description_passes_without_mutation</code>, <code>unknown_only_when_no_observed_description</code>, <code>fabricated_or_extra_claims_rejected</code>, <code>unobtained_context_cannot_support_description</code>, <code>string_or_incomplete_object_rejected</code> |
| [test_integration.py](../../research/finance_program_v1/evaluation/runtime/tests/test_integration.py) | 回归测试，检查 integration 的行为。<br><code>real_controller_publishes_grounded_value_and_terminates</code>, <code>no_hidden_retrieval_before_acquisition</code>, <code>unsupported_output_fails_without_autofinalize</code> |

## research/finance_program_v1/evaluation/runtime/vendor

| 文件 | 作用 |
| --- | --- |
| [common.py](../../research/finance_program_v1/evaluation/runtime/vendor/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Pure helpers for an isolated, assistant-only semantic-Skill SFT pilot.<br><code>sha256</code>, <code>read_json</code>, <code>read_jsonl</code>, <code>write_json</code>, <code>fingerprint</code>, <code>validate_completed_adapter</code> |
| [comparison_output.py](../../research/finance_program_v1/evaluation/runtime/vendor/comparison_output.py) | 解析并校验候选比较响应的结构。<br>Strict compact comparison wire parser; no registry, backend, or state access.<br><code>ComparisonOutputError</code>, <code>parse_comparison_output</code> |
| [evidence_roles.py](../../research/finance_program_v1/evaluation/runtime/vendor/evidence_roles.py) | 组织可用证据及其来源，支持后续查询、比较或分类。<br>Source roles and a copied Top1-only comparison explanation projection.<br><code>acquired_source</code>, <code>evidence_roles</code>, <code>project_top1_evidence</code> |
| [grounded_semantics.py](../../research/finance_program_v1/evaluation/runtime/vendor/grounded_semantics.py) | 将输出值与已取得的原文核对，检查抽取结果的格式和依据。<br>Versioned extractive grounding, not an automatic semantic-truth judge.<br><code>validate_value</code>, <code>valid_shape</code>, <code>make_messages</code>, <code>validate_observation</code> |
| [pool_availability.py](../../research/finance_program_v1/evaluation/runtime/vendor/pool_availability.py) | 记录或索引当前允许使用的证据和查询结果。<br>Record-local query evidence. Never accesses the private metadata lookup.<br><code>initialize</code>, <code>status</code>, <code>target_name</code>, <code>targets</code>, <code>blocked</code>, <code>observe</code> |
| [pool_bindings.py](../../research/finance_program_v1/evaluation/runtime/vendor/pool_bindings.py) | 将已观测的值绑定到下一次工具调用的参数。<br>Controller-owned argument transport; no semantic or execution decisions.<br><code>strict_equal</code>, <code>bind_call</code> |
| [pool_catalog.py](../../research/finance_program_v1/evaluation/runtime/vendor/pool_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Frozen P14/F66 interfaces and one-time separate contract installation.<br><code>pool_catalog</code>, <code>purpose</code>, <code>install_contracts</code> |
| [pool_metadata.py](../../research/finance_program_v1/evaluation/runtime/vendor/pool_metadata.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Private-identity, label-free access to one canonical Val metadata source.<br><code>present</code>, <code>PoolMetadata</code> |
| [pool_runtime.py](../../research/finance_program_v1/evaluation/runtime/vendor/pool_runtime.py) | 管理候选工具、元数据访问及原生语义执行。<br>Common dynamic controller, scoped metadata paths and native semantic execution.<br><code>valid_evidence_value</code>, <code>validated_evidence_values</code>, <code>acquired_raw</code>, <code>assemble_pool_evidence</code>, <code>pool_final_evidence</code>, <code>publish_state</code> |

## research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/__init__.py) | 初始化 Python 包。<br>agent: 数据分类分级智能体核心（schemas / taxonomy / prompts）。 |

## research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/__init__.py) | 初始化 Python 包。<br>Static and dynamic DSL orchestration contracts and CPU test runtime. |
| [agent_loop.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/agent_loop.py) | 在预算内反复读取观测、选择一次工具调用、执行并记录状态，直到终止。<br>Observation-driven, bounded orchestration for one Tool Call per turn.<br><code>ActionError</code>, <code>EarlyStopError</code>, <code>LoopConfig</code>, <code>LoopEvent</code>, <code>LoopState</code>, <code>PolicyDecision</code> |
| [artifact_projection.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/artifact_projection.py) | 将运行过程中的轨迹转成可持久化的实验记录。<br>Project in-memory Agent Loop traces into label-isolated run artifacts.<br><code>project_trace</code> |
| [catalog.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>First-version Skill catalog used by the local planner/validator.<br><code>SkillSpec</code>, <code>default_catalog</code>, <code>dynamic_loop_catalog</code> |
| [category_catalog.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/category_catalog.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Frozen Registry views with a strict label-only Top-K information boundary.<br><code>CategoryCatalog</code> |
| [contracts.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>JSON-compatible contracts for the DSL orchestration layer.<br><code>MetadataRecord</code>, <code>ToolCall</code>, <code>Program</code>, <code>StandardEntry</code> |
| [metadata_lookup.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/metadata_lookup.py) | 准备可查询的字段元数据，按请求查找并返回可用信息。<br>Label-isolated lookup of real field metadata for an explicit DSL call.<br><code>FieldMetadataLookup</code> |
| [metrics.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/metrics.py) | 汇总预测指标并比较联合正确等任务结果。<br>Auditable metrics for local Program execution traces.<br><code>summarize_trace</code>, <code>summarize_traces</code> |
| [model_skill_executor.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/model_skill_executor.py) | 将模型生成接入具体 Skill，取得可交还给控制器的输出。<br>Model-independent adapters for policy generation and semantic Skill execution.<br><code>SkillExecutionError</code>, <code>metadata_availability_handler</code>, <code>make_standard_search_handler</code>, <code>make_field_metadata_handler</code>, <code>make_table_fields_handler</code>, <code>parse_skill_observation</code> |
| [planner.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/planner.py) | 生成供控制器执行的步骤或完整程序。<br>Prompt construction and model-independent Program planning adapters.<br><code>PlannerError</code>, <code>PlannerResult</code>, <code>build_planner_messages</code>, <code>parse_program_response</code>, <code>PromptPlanner</code>, <code>TransformersTextGenerator</code> |
| [retrieval.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/retrieval.py) | 根据当前请求检索类别候选并验证返回结果。<br>Auditable Top-K retrieval backends for frozen standard registries.<br><code>RetrievalError</code>, <code>RetrievalResult</code>, <code>format_retrieval_query</code>, <code>validate_ranked_candidates</code>, <code>LexicalRetriever</code>, <code>CatalogModelRetriever</code> |
| [runtime.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/runtime.py) | 为所在实验装配其指定版本的运行环境。<br>CPU-only deterministic indexes and a mock Skill executor.<br><code>KnowledgeBase</code>, <code>Observation</code>, <code>ExecutionTrace</code>, <code>MockSkillExecutor</code>, <code>execute_program</code> |
| [skill_loader.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/skill_loader.py) | 加载每个 Skill 的规范并检查定义格式。<br>Strict loader for one Markdown contract per orchestration Skill.<br><code>SkillContractError</code>, <code>SkillContract</code>, <code>SkillLoader</code> |
| [table_field_lookup.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/table_field_lookup.py) | 定义或执行按表、字段查询元数据的工具调用。<br>Label-isolated, bounded lookup of neighboring fields in one real table.<br><code>TableFieldLookup</code> |
| [topk_selection.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/topk_selection.py) | 从已有候选或结果中进行比较和选择。<br>Label-free, deterministic balanced presentation and exact vote aggregation.<br><code>balanced_options</code>, <code>ranking_scores</code>, <code>aggregate_rankings</code> |
| [validator.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/agent/orchestration/validator.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Static validation for planner-produced Programs.<br><code>ValidationIssue</code>, <code>resolve_reference</code>, <code>validate_program</code>, <code>assert_valid_program</code> |

## research/finance_program_v1/evaluation/runtime/vendor/runtime/code/script/orchestration

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/script/orchestration/__init__.py) | 标记该目录为可导入的 Python 包。<br>CPU-only helpers for exercising orchestration contracts locally. |
| [run_agent_loop_batch.py](../../research/finance_program_v1/evaluation/runtime/vendor/runtime/code/script/orchestration/run_agent_loop_batch.py) | 调度当前任务或一批字段的处理流程。<br>Run and evaluate CPU-scripted dynamic Agent Loops without loading a model.<br><code>ArtifactPaths</code>, <code>select_pilot_rows</code>, <code>pending_rows_for_resume</code>, <code>load_experiment_variants</code>, <code>build_model_controller</code>, <code>build_run_manifest</code> |

## research/finance_program_v1/evaluation/runtime/vendor

| 文件 | 作用 |
| --- | --- |
| [study.py](../../research/finance_program_v1/evaluation/runtime/vendor/study.py) | 定义实验研究使用的样本、版本或指标。<br>Frozen full-pool study identity and independently reconstructible metrics.<br><code>load_config</code>, <code>select_cohorts</code>, <code>adapter_route</code>, <code>execution_files</code>, <code>freeze_study</code>, <code>check_study</code> |

## research/finance_program_v1/evaluation/tests

| 文件 | 作用 |
| --- | --- |
| [test_adapter_inventory.py](../../research/finance_program_v1/evaluation/tests/test_adapter_inventory.py) | 回归测试，检查 adapter inventory 的行为。<br>Actual PEFT0.21 serialized suffix reduction must expand to the original 40 layers.<br><code>real_three_suffixes_resolve_to_all_forty_layers</code>, <code>missing_pair_rejected</code>, <code>wrong_shape_rejected</code>, <code>suffix_matching_extra_vision_module_rejected</code>, <code>changed_rank_or_dropout_rejected</code>, <code>extra_weight_or_duplicate_rejected</code> |
| [test_cpu_proof_identity.py](../../research/finance_program_v1/evaluation/tests/test_cpu_proof_identity.py) | 回归测试，检查 cpu proof identity 的行为。<br><code>current_complete_identity_accepted</code>, <code>stale_configuration_rejected</code>, <code>stale_validator_dependencies_rejected</code>, <code>stale_verifier_rejected</code>, <code>wrong_version_or_completion_rejected</code> |
| [test_gates.py](../../research/finance_program_v1/evaluation/tests/test_gates.py) | 回归测试，检查 gates 的行为。<br><code>changed_adapter_after_training_acceptance_rejected</code>, <code>ready_requires_all_actual_exits</code>, <code>wrong_signature_or_live_writer_rejected</code>, <code>eos_covers_actual_base_and_supervised_eos</code>, <code>trusted_planner_only</code>, <code>ids_full_fixed_denominator_and_disjoint</code> |
| [test_metrics.py](../../research/finance_program_v1/evaluation/tests/test_metrics.py) | 回归测试，检查 metrics 的行为。<br><code>missing_nonterminal_wrong_stay_in_denominator</code>, <code>paired_retains_regressions</code>, <code>only_retrieval_steps_define_top5_history</code> |
| [test_records.py](../../research/finance_program_v1/evaluation/tests/test_records.py) | 回归测试，检查 records 的行为。<br><code>missing_or_changed_request_not_silently_consumed</code>, <code>unconsumed_call_fails</code>, <code>route_must_follow_trusted_system</code> |
| [test_routing_state.py](../../research/finance_program_v1/evaluation/tests/test_routing_state.py) | 回归测试，检查 routing state 的行为。<br><code>generation_error_always_restores_disabled_layers</code> |
| [test_watch.py](../../research/finance_program_v1/evaluation/tests/test_watch.py) | 回归测试，检查 watch 的行为。<br><code>exiting_process_is_not_a_watcher_failure</code> |

## research/finance_program_v1/evaluation

| 文件 | 作用 |
| --- | --- |
| [verify_training.py](../../research/finance_program_v1/evaluation/verify_training.py) | 校验本版本的运行记录、发布文件或模型训练证据。<br>CPU-only replacement audit for PEFT-normalized target suffix serialization.<br><code>main</code> |
| [watch.py](../../research/finance_program_v1/evaluation/watch.py) | 监测任务进度及完成状态。<br>Detached CPU watcher; no GPU allocations before completed training acceptance.<br><code>now</code>, <code>live</code>, <code>event</code>, <code>parent_state</code>, <code>cpu_proof</code>, <code>resource</code> |

## research/finance_program_v1/publication_tests

| 文件 | 作用 |
| --- | --- |
| [test_dependency_closure.py](../../research/finance_program_v1/publication_tests/test_dependency_closure.py) | 回归测试，检查 dependency closure 的行为。<br>Fresh-process public entrypoint checks; no private workspace or model calls.<br><code>mainline_uses_one_complete_f66_runtime</code>, <code>teacher_recorded_audit_and_runtime_have_local_code</code>, <code>legacy_revision_helper_has_no_private_import</code>, <code>teacher_nonterminal_trace_replays_and_rejects_tampering</code> |
| [test_redaction.py](../../research/finance_program_v1/publication_tests/test_redaction.py) | 回归测试，检查 redaction 的行为。<br><code>actual_program_and_outcome_preserved_without_private_text</code>, <code>failures_and_invalid_planner_attempts_not_deleted</code>, <code>literal_dynamic_arguments_redacted_and_disclosed</code>, <code>trace_identity_required</code> |

## research/finance_program_v1/sft

| 文件 | 作用 |
| --- | --- |
| [archive_run.py](../../research/finance_program_v1/sft/archive_run.py) | 收集已完成的 GPU 实验产物，并按冻结的参考答案离线计分。<br>Immutable complete post-stage evidence snapshot; excludes external base weights.<br><code>main</code> |
| [completion_loss.py](../../research/finance_program_v1/sft/completion_loss.py) | 实现监督学习或策略学习使用的损失函数。<br>Full-context causal loss using only logits needed for assistant supervision.<br><code>completion_cross_entropy</code> |
| [export_dataset.py](../../research/finance_program_v1/sft/export_dataset.py) | 导出训练数据或已格式化的工具轨迹。<br>Export only frozen, actually executed initial Planner supervision; no labels.<br><code>read</code>, <code>sha</code>, <code>save</code>, <code>validate_selection</code>, <code>reject_label_keys</code>, <code>extract_example</code> |
| [pipeline.py](../../research/finance_program_v1/sft/pipeline.py) | 调度当前任务或一批字段的处理流程。<br>One detached, mutually exclusive trial -&gt; fresh formal training pipeline.<br><code>now</code>, <code>claim_launch</code>, <code>formal_gate</code>, <code>gpu_snapshot</code>, <code>run</code>, <code>main</code> |
| [runtime_io.py](../../research/finance_program_v1/sft/runtime_io.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Exclusive evidence writes and frozen-file identity checks; no credentials.<br><code>digest</code>, <code>read</code>, <code>put</code>, <code>verify_manifest</code> |

## research/finance_program_v1/sft/tests

| 文件 | 作用 |
| --- | --- |
| [test_completion_loss.py](../../research/finance_program_v1/sft/tests/test_completion_loss.py) | 回归测试，检查 completion loss 的行为。<br><code>suffix_matches_full_causal_loss_and_gradient</code>, <code>mask_hole_rejected</code>, <code>missing_boundary_logits_rejected</code> |
| [test_dataset.py](../../research/finance_program_v1/sft/tests/test_dataset.py) | 回归测试，检查 dataset 的行为。<br><code>real_response_and_original_messages_only</code>, <code>reject_unterminated</code>, <code>reject_response_not_actual_plan</code>, <code>reject_future_or_assistant_message</code>, <code>reject_gold_in_message_payload</code>, <code>reject_incomplete_f66_library</code> |
| [test_encoding.py](../../research/finance_program_v1/sft/tests/test_encoding.py) | 回归测试，检查 encoding 的行为。<br><code>only_response_and_eos_supervised</code>, <code>overlength_rejected_not_truncated</code>, <code>missing_eos_rejected</code>, <code>boundary_change_rejected</code> |
| [test_pipeline.py](../../research/finance_program_v1/sft/tests/test_pipeline.py) | 回归测试，检查 pipeline 的行为。<br><code>launch_claim_is_exclusive</code>, <code>nonzero_trial_exit_blocks_formal</code>, <code>zero_trial_exit_without_proof_blocks_formal</code> |
| [test_training_contract.py](../../research/finance_program_v1/sft/tests/test_training_contract.py) | 回归测试，检查 training contract 的行为。<br><code>last_eight_examples_retained</code>, <code>trial_requires_actual_longest_source_and_data</code>, <code>trial_rejects_nonfinite_or_no_update</code>, <code>busy_gpu_rejected_even_if_our_lock_is_free</code>, <code>wrong_uuid_rejected</code>, <code>idle_exact_three_gpu_gate</code> |

## research/finance_program_v1/sft

| 文件 | 作用 |
| --- | --- |
| [token_audit.py](../../research/finance_program_v1/sft/token_audit.py) | 检查生成或分词过程的记录与限制。<br>Full, untruncated student chat encoding and assistant-only suffix audit.<br><code>encode_training_row</code>, <code>main</code> |
| [train_student.py](../../research/finance_program_v1/sft/train_student.py) | 运行所在实验的模型训练与产物保存。<br>Fresh-base Planner LoRA: actual longest-source trial, then one full epoch.<br><code>main</code> |
| [training_contract.py](../../research/finance_program_v1/sft/training_contract.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Pure gates shared by the full-length trial, training, and monitoring.<br><code>expected_steps</code>, <code>validate_trial</code>, <code>validate_gpu_snapshot</code> |

## research/finance_program_v1/teacher

| 文件 | 作用 |
| --- | --- |
| [budget_base.py](../../research/finance_program_v1/teacher/budget_base.py) | 按本文件处理的资源类型计算、检查或分配预算。<br>Append-only cross-process campaign accounting; no secret or response bodies.<br><code>PersistentBudget</code>, <code>RunBudget</code> |
| [campaign_budget.py](../../research/finance_program_v1/teacher/campaign_budget.py) | 按本文件处理的资源类型计算、检查或分配预算。<br>Versioned, anchored limit extensions; original accounting and atomic locks reused.<br><code>PersistentBudget</code>, <code>RunBudget</code> |
| [collect.py](../../research/finance_program_v1/teacher/collect.py) | 采集教师或模型在指定字段上的回答与执行过程，保存可核对的记录。<br>Explicit local bridge to the new grounded runtime, old evidence stays immutable.<br><code>read</code>, <code>sha</code>, <code>label_free</code>, <code>verify</code>, <code>verify_program</code> |
| [detached.py](../../research/finance_program_v1/teacher/detached.py) | 独立启动或管理后台实验进程。<br>CPU-only detached continuation. Raw trajectories stay pending human review.<br><code>read</code>, <code>sha</code>, <code>now</code>, <code>select_ids</code>, <code>verify_files</code>, <code>verify</code> |
| [pilot_audit.py](../../research/finance_program_v1/teacher/pilot_audit.py) | 审计试运行留下的逐次请求、回答和重试记录。<br>Retry-aware recorded-I/O replay helpers; no private post-hoc gold audit.<br><code>validate_record</code>, <code>replay_retry_one</code>, <code>read_records</code> |
| [policy.py](../../research/finance_program_v1/teacher/policy.py) | 定义该版本的决策条件，供执行流程选择下一步行为。<br>Explicit protocol variant: transport doesn't inject data or repair outputs.<br><code>apply_policy</code> |
| [retry_backend.py](../../research/finance_program_v1/teacher/retry_backend.py) | 为模型调用提供受限的重试处理。<br>One recorded transport retry, shared atomic request/usage safety counters.<br><code>retryable</code>, <code>Budget</code>, <code>RetryBackend</code> |
| [teacher_api.py](../../research/finance_program_v1/teacher/teacher_api.py) | 接入教师模型服务并记录其响应。<br>Strict, bounded, credential-free-on-disk Bailian SSE backend.<br><code>save</code>, <code>digest</code>, <code>CompletionError</code>, <code>parse_sse</code>, <code>role</code>, <code>api_messages</code> |

## research/finance_program_v1/teacher/tests

| 文件 | 作用 |
| --- | --- |
| [test_detached.py](../../research/finance_program_v1/teacher/tests/test_detached.py) | 回归测试，检查 detached 的行为。<br><code>select_ids_excludes_all_used_and_never_overfills</code>, <code>duplicate_source_is_rejected</code>, <code>verify_detects_modified_file</code>, <code>seal_verifies_archive_and_refuses_overwrite</code>, <code>inherited_budget_does_not_reset</code> |
| [test_retry.py](../../research/finance_program_v1/teacher/tests/test_retry.py) | 回归测试，检查 retry 的行为。<br><code>retry_is_only_transient_and_not_semantic_repair</code>, <code>retry_preserves_attempts_and_returns_only_complete_final</code>, <code>shared_budget_is_atomic_under_parallel_sources</code> |
| [test_teacher.py](../../research/finance_program_v1/teacher/tests/test_teacher.py) | 回归测试，检查 teacher 的行为。<br><code>sse_separates_reasoning_and_complete_final_content</code>, <code>incomplete_sse_never_enters_executor</code>, <code>route_uses_only_trusted_first_system_header</code>, <code>metadata_whitelist_never_keeps_labels</code>, <code>api_json_instruction_is_explicit_and_does_not_mutate_executor_messages</code>, <code>transport_interruption_retains_received_partial_events</code> |

## research/finance_program_v1/tools

| 文件 | 作用 |
| --- | --- |
| [redact_trajectories.py](../../research/finance_program_v1/tools/redact_trajectories.py) | 从待交付的轨迹中移除需脱敏的内容。<br>Public, lossy trajectory projection. Never use this output as training/replay data.<br><code>digest</code>, <code>public_trace</code> |
