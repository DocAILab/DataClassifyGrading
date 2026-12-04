# 项目级测试

[返回逐文件索引](README.md) · 本页共 49 个文件。

## tests/analysis

| 文件 | 作用 |
| --- | --- |
| [test_aggregate_joint_metrics.py](../../tests/analysis/test_aggregate_joint_metrics.py) | 回归测试，检查 aggregate joint metrics 的行为。<br>Singleton shougang metric summary.<br><code>summary_is_single_shougang_report_without_cross_dataset_average</code>, <code>cli_rejects_missing_or_extra_dataset_and_writes_atomic_report</code>, <code>invalid_metric_range_is_rejected</code> |
| [test_prompt_conflicts.py](../../tests/analysis/test_prompt_conflicts.py) | 回归测试，检查 prompt conflicts 的行为。<br>Formal shougang field-only prompt identifiability gate.<br><code>same_prompt_key_with_multiple_joint_targets_is_blocking_and_redacted</code>, <code>duplicate_prompt_with_same_target_is_identifiable</code>, <code>nonformal_dataset_is_rejected</code>, <code>different_standard_hashes_are_different_prompt_contracts</code>, <code>cli_writes_redacted_blocking_report</code>, <code>missing_joint_contract_fields_fail_fast</code> |

## tests/common

| 文件 | 作用 |
| --- | --- |
| [test_record_environment.py](../../tests/common/test_record_environment.py) | 回归测试，检查 record environment 的行为。<br>Deterministic, secret-free training environment manifest.<br><code>collect_environment_records_fixed_packages_and_gpu_without_env_dump</code>, <code>cli_writes_atomic_json_and_refuses_overwrite</code> |

## tests

| 文件 | 作用 |
| --- | --- |
| [conftest.py](../../tests/conftest.py) | 为本目录下的 pytest 测试准备共享导入路径或测试环境。 |

## tests/evaluation

| 文件 | 作用 |
| --- | --- |
| [test_classification.py](../../tests/evaluation/test_classification.py) | 回归测试，检查 classification 的行为。<br><code>stage1_evaluation_separates_format_contract_and_recall</code>, <code>stage2_evaluation_separates_membership_and_correctness</code> |
| [test_classification_choices.py](../../tests/evaluation/test_classification_choices.py) | 回归测试，检查 classification choices 的行为。<br>Evaluation adapters: model outputs speak choice ids, evaluation stays canonical.<br><code>stage1_choices_decode_and_recall_ground_truth</code>, <code>stage1_choices_not_recalled_is_contract_valid</code>, <code>stage1_choices_reject_unknown_choice_id</code>, <code>stage1_choices_reject_duplicates_and_wrong_count</code>, <code>stage1_choices_reject_non_json</code>, <code>stage2_choices_decode_local_id_to_canonical</code> |
| [test_evaluate_true_e2e.py](../../tests/evaluation/test_evaluate_true_e2e.py) | 回归测试，检查 evaluate true e2e 的行为。<br>Synthetic end-to-end evaluator tests.<br><code>stage1_hit_and_stage2_correct_true_e2e</code>, <code>stage1_hit_and_stage2_wrong_true_e2e_fails</code>, <code>stage1_miss_stage2_still_uses_predicted_top5_and_fails</code>, <code>malformed_stage1_never_raises</code>, <code>malformed_stage2_never_raises</code>, <code>stage2_candidates_exactly_equal_predicted_top5</code> |
| [test_synthetic_classification_smoke.py](../../tests/evaluation/test_synthetic_classification_smoke.py) | 回归测试，检查 synthetic classification smoke 的行为。<br><code>two_stage_classification_runs_with_synthetic_local_assets</code> |

## tests/preprocessing

| 文件 | 作用 |
| --- | --- |
| [test_migrate_ids.py](../../tests/preprocessing/test_migrate_ids.py) | 回归测试，检查 migrate ids 的行为。<br>Audited stable-ID migration when original tabular import is unavailable.<br><code>migration_changes_only_id_and_writes_hash_report</code>, <code>migration_rejects_identity_collisions_without_output</code> |
| [test_processor_determinism.py](../../tests/preprocessing/test_processor_determinism.py) | 回归测试，检查 processor determinism 的行为。<br>Determinism and label-semantics tests for the preprocessing layer.<br><code>sample_id_independent_of_input_filename</code>, <code>sample_id_independent_of_source_row_order</code>, <code>trailing_code_detected_and_kept_by_default</code>, <code>rewrite_rules_are_auditable</code>, <code>rewrite_rule_is_scoped_to_its_classification_field</code>, <code>unknown_rewrite_rule_field_fails</code> |
| [test_split_canonical_order.py](../../tests/preprocessing/test_split_canonical_order.py) | 回归测试，检查 split canonical order 的行为。<br>Row-order insensitivity and report-anchor tests for the splitter.<br><code>split_ignores_input_row_order</code>, <code>report_carries_reproducibility_anchors</code> |

## tests/rl

| 文件 | 作用 |
| --- | --- |
| [test_cascade.py](../../tests/rl/test_cascade.py) | 回归测试，检查 cascade 的行为。<br><code>formal_stage2_shape_is_strict_and_shared</code>, <code>direct_cascade_runs_stage2_on_valid_miss_and_uses_actual_candidates</code>, <code>invalid_stage1_terminates_without_stage2_and_still_has_two_segments</code>, <code>formal_cascade_rejects_empty_field_name</code>, <code>formal_cascade_requires_grading_and_level_labels</code>, <code>rloo_groups_by_original_source_id_not_shared_metadata_group</code> |
| [test_cascade_agent_loop.py](../../tests/rl/test_cascade_agent_loop.py) | 回归测试，检查 cascade agent loop 的行为。<br>CPU-visible contract for the VeRL 0.9 native-tool AgentLoop adapter.<br><code>source_contract_is_shougang_native_tools_and_four_metadata_fields</code>, <code>final_policy_segment_supports_no_single_and_multi_tool_paths</code>, <code>final_text_rule_and_reward_cover_native_terminal_shapes</code>, <code>missing_verl_fails_at_adapter_construction_not_module_import</code>, <code>real_adapter_subclasses_official_tool_agent_loop</code> |
| [test_evaluate_native_tool_loop.py](../../tests/rl/test_evaluate_native_tool_loop.py) | 回归测试，检查 evaluate native tool loop 的行为。<br><code>normalize_rl_row_keeps_exact_agent_loop_contract</code>, <code>normalize_trajectory_row_uses_only_system_and_user_messages</code>, <code>normalize_row_fails_closed</code>, <code>gate_bounds_are_inclusive</code> |
| [test_native_tools.py](../../tests/rl/test_native_tools.py) | 回归测试，检查 native tools 的行为。<br><code>search_is_deterministic_fixed_top5_and_hides_canonical_ids</code>, <code>helpers_are_batched_bounded_and_use_only_opaque_ids</code>, <code>corpus_must_exactly_cover_registry</code>, <code>final_answer_is_strict_global_choice_and_joint_exact_match</code>, <code>final_answer_rejects_old_manual_or_nonexact_shapes</code>, <code>scope_restricts_search_and_browse_lists_groups</code> |
| [test_rl_export_atomicity.py](../../tests/rl/test_rl_export_atomicity.py) | 回归测试，检查 rl export atomicity 的行为。<br>Atomic joint RL source-release CLI.<br><code>success_publishes_passed_validated_release</code>, <code>existing_release_is_never_overwritten</code>, <code>failed_validation_leaves_no_release_and_writes_separate_audit</code> |
| [test_rl_verl_compat.py](../../tests/rl/test_rl_verl_compat.py) | 回归测试，检查 rl verl compat 的行为。<br>VeRL 0.9 compatibility seam for the native-tool RL contract.<br><code>rl_reward_rejects_half_configured_joint_context</code>, <code>rl_reward_joint_context_requires_approved_level</code>, <code>exported_rl_parquet_has_verl_five_field_contract</code>, <code>official_agent_loop_api_and_reward_tensor_probe</code>, <code>agent_loop_config_loads_as_named_hydra_entries</code>, <code>cascade_agent_loop_uses_official_verl_09_tool_interface</code> |
| [test_rloo_experiment.py](../../tests/rl/test_rloo_experiment.py) | 回归测试，检查 rloo experiment 的行为。<br><code>command_selects_rloo_without_changing_task_framework</code>, <code>direct_mode_supports_explicit_disabled_checkpoint</code>, <code>direct_static_view_supports_explicit_positive_checkpoint_frequency</code>, <code>tool_loop_rejects_nonpositive_save_frequency</code>, <code>skip_reference_provenance_is_dry_run_only</code>, <code>direct_preflight_summary_is_mode_aware</code> |
| [test_validate_cascade.py](../../tests/rl/test_validate_cascade.py) | 回归测试，检查 validate cascade 的行为。<br>Formal Stage1-only shougang release validation.<br><code>passthrough_materialization_is_singleton_and_unit_weight</code>, <code>formal_shougang_release_is_stage1_only_and_contract_valid</code>, <code>legacy_joint_report_and_finance_rows_fail_closed</code>, <code>synthetic_shougang_release_to_mixture_validation_and_provenance</code> |

## tests/sft

| 文件 | 作用 |
| --- | --- |
| [test_export_atomicity.py](../../tests/sft/test_export_atomicity.py) | 回归测试，检查 export atomicity 的行为。<br>CLI-level SFT release publication is atomic and auditable.<br><code>success_publishes_validated_release_without_staging_leftovers</code>, <code>nonempty_existing_release_is_never_overwritten_and_failure_is_audited</code>, <code>passed_report_is_complete_before_atomic_rename</code>, <code>validation_failure_cleans_staging_and_does_not_publish</code>, <code>failed_audit_cannot_be_nested_in_old_release</code> |
| [test_export_embedded_split_and_gate.py](../../tests/sft/test_export_embedded_split_and_gate.py) | 回归测试，检查 export embedded split and gate 的行为。<br>Embedded-split consumption and the label-gap export gate (schema v2).<br><code>embedded_split_export_and_sha256</code>, <code>label_gap_blocks_export_without_waiver</code>, <code>label_gap_waivers_are_recorded</code>, <code>resolved_record_without_split_fails_fast</code>, <code>legacy_split_dir_join_still_supported</code>, <code>legacy_split_dir_unknown_id_fails_fast</code> |
| [test_export_tool_trajectories.py](../../tests/sft/test_export_tool_trajectories.py) | 回归测试，检查 export tool trajectories 的行为。<br>CLI-level tool-trajectory release publication is atomic and auditable.<br><code>success_publishes_validated_release_without_staging_leftovers</code>, <code>new_collect_requires_independent_tool_think_slots</code>, <code>new_schema_empty_terminal_is_refused_and_audited</code>, <code>nonempty_output_dir_is_refused_and_audited</code>, <code>legacy_single_string_file_assemble_cli_roundtrip</code>, <code>failed_export_does_not_publish_and_writes_audit</code> |
| [test_grading_joint.py](../../tests/sft/test_grading_joint.py) | 回归测试，检查 grading joint 的行为。<br>Joint classification+grading Stage 2 head (GradingConfig) end-to-end.<br><code>stage2_joint_prompt_contains_rubric_and_dual_key_contract</code>, <code>joint_export_rows_carry_level_and_validate</code>, <code>records_without_level_are_excluded_and_counted</code>, <code>level_gap_blocks_export</code>, <code>evaluation_reward_joint_semantics</code> |
| [test_launcher.py](../../tests/sft/test_launcher.py) | 回归测试，检查 launcher 的行为。<br>The SFT launcher forwards an explicit VeRL 0.8 Hydra argument array.<br><code>launcher_forwards_argv_as_hydra_overrides</code>, <code>launcher_rejects_sdpa_without_explicit_padding_binding</code> |
| [test_merge_lora_checkpoint.py](../../tests/sft/test_merge_lora_checkpoint.py) | 回归测试，检查 merge lora checkpoint 的行为。<br>Fail-closed checks around the verified single-rank LoRA merge seam.<br><code>discovers_only_verified_single_rank_layout</code>, <code>checkpoint_requires_meta_and_unambiguous_model_file</code>, <code>lora_spec_requires_valid_meta_and_lora_keys</code>, <code>merge_output_must_be_new</code> |
| [test_record_checkpoint.py](../../tests/sft/test_record_checkpoint.py) | 回归测试，检查 record checkpoint 的行为。<br>Strict reference-checkpoint release and verification tests.<br><code>tree_hash_is_content_and_layout_sensitive</code>, <code>provenance_verifies_release_inputs_and_final_model</code>, <code>shougang_provenance_requires_and_binds_singleton_prompt_bundle</code>, <code>old_joint_and_finance_release_artifacts_fail_closed</code>, <code>shougang_provenance_rejects_standalone_reports_without_serialized_bundle</code>, <code>failed_or_forged_export_release_is_rejected</code> |
| [test_tool_trajectories.py](../../tests/sft/test_tool_trajectories.py) | 回归测试，检查 tool trajectories 的行为。<br>Generator/validator tests for the tool-trajectory SFT pipeline.<br><code>all_four_classes_present_in_every_split</code>, <code>direct_trajectory_has_no_tools</code>, <code>tool_classes_follow_assistant_tool_alternation</code>, <code>validator_requires_reasoning_on_every_assistant_turn</code>, <code>validator_enforces_tool_think_64_token_cap</code>, <code>terminal_json_is_the_only_label_and_matches_ground_truth</code> |
| [test_tool_trajectory_stats.py](../../tests/sft/test_tool_trajectory_stats.py) | 回归测试，检查 tool trajectory stats 的行为。<br>Rendering-snapshot and token-budget tests with a deterministic stub.<br><code>snapshot_covers_every_split_and_class_deterministically</code>, <code>budget_reports_char_and_token_stats</code>, <code>over_limit_detection</code>, <code>chars_only_without_tokenizer</code>, <code>rejects_nonpositive_max_length</code> |
| [test_validate_cli.py](../../tests/sft/test_validate_cli.py) | 回归测试，检查 validate cli 的行为。<br><code>validate_cli_accepts_grading_config</code> |
| [test_verl_compat.py](../../tests/sft/test_verl_compat.py) | 回归测试，检查 verl compat 的行为。<br>VeRL 0.8 compatibility seam for the exported SFT parquet contract.<br><code>exported_parquet_loads_through_verl_08_multiturn_dataset</code> |

## tests/task

| 文件 | 作用 |
| --- | --- |
| [test_canonical_builder.py](../../tests/task/test_canonical_builder.py) | 回归测试，检查 canonical builder 的行为。<br>Synthetic end-to-end tests for the canonical builder (schema v2).<br><code>canonical_rejects_stale_record_id</code>, <code>canonical_rejects_duplicate_stable_record_ids</code>, <code>resolved_full_path_and_v2_enrichment</code>, <code>empty_level_kept_explicit_and_identity_projection</code>, <code>same_leaf_name_under_different_parents_distinct_ids</code>, <code>placeholder_dash_under_many_paths_excluded</code> |
| [test_canonical_split.py](../../tests/task/test_canonical_split.py) | 回归测试，检查 canonical split 的行为。<br>Canonical-layer splitting: resolution-aware exclusions, write-back, determinism and CLI behavior.<br><code>unresolved_records_never_enter_splits</code>, <code>random_split_repairs_category_and_level_gaps_without_changing_sizes</code>, <code>train_coverage_is_explicit_formal_gate_not_unconditional</code>, <code>group_key_empty_is_excluded_with_reason</code>, <code>split_write_back_is_byte_identical_on_rerun</code>, <code>cli_end_to_end_and_overwrite_guard</code> |
| [test_contracts_and_prompts.py](../../tests/task/test_contracts_and_prompts.py) | 回归测试，检查 contracts and prompts 的行为。<br><code>prompts_use_choice_protocol_without_canonical_ids</code>, <code>duplicate_names_use_synthetic_parent_suffixes</code>, <code>answer_builders_roundtrip_canonical_ids</code>, <code>contracts_reject_invalid_shapes</code>, <code>grading_config_is_strict_and_rejects_unknown_fields</code>, <code>graded_context_requires_both_heads_or_neither</code> |
| [test_dataset_config.py](../../tests/task/test_dataset_config.py) | 回归测试，检查 dataset config 的行为。<br><code>synthetic_dataset_config_loads_from_explicit_path</code>, <code>dataset_config_collection_has_no_implicit_builtins</code>, <code>duplicate_dataset_configs_fail</code>, <code>registry_derivation_and_projection_fields_round_trip</code>, <code>invalid_registry_derivation_rejected</code>, <code>shared_standard_requires_registry_source</code> |
| [test_grading_manifest.py](../../tests/task/test_grading_manifest.py) | 回归测试，检查 grading manifest 的行为。<br>Formal shougang grading-standard manifest.<br><code>manifest_loads_and_verifies_formal_shougang_standard</code>, <code>manifest_rejects_non_data_level_ground_truth_field</code>, <code>manifest_direct_constructor_rejects_non_data_level_configs</code>, <code>manifest_rejects_missing_extra_or_tampered_standards</code> |
| [test_identity.py](../../tests/task/test_identity.py) | 回归测试，检查 identity 的行为。<br>Contract tests for stable record identity.<br><code>stable_record_id_uses_dataset_and_metadata_identity</code>, <code>stable_record_id_rejects_missing_identity_metadata</code> |
| [test_parser.py](../../tests/task/test_parser.py) | 回归测试，检查 parser 的行为。<br><code>stage1_parser_accepts_only_the_exact_json_shape</code>, <code>stage2_parser_requires_one_string_answer</code>, <code>parser_rejects_duplicate_json_keys</code> |
| [test_parser_choices.py](../../tests/task/test_parser_choices.py) | 回归测试，检查 parser choices 的行为。<br>Shared choice-aware parser tests using anonymous synthetic ids.<br><code>stage1_valid_choice_decodes_to_canonical_ids</code>, <code>stage1_unknown_choice_id_fails_constraints</code>, <code>stage1_duplicate_and_wrong_count_fail_constraints</code>, <code>stage1_malformed_json_is_format_failure</code>, <code>stage1_valid_choice_without_ground_truth_still_decodes</code>, <code>stage2_valid_local_answer_decodes_positionally</code> |
| [test_resolver_synthetic.py](../../tests/task/test_resolver_synthetic.py) | 回归测试，检查 resolver synthetic 的行为。<br><code>path_target_resolution_uses_explicit_synthetic_config</code>, <code>code_target_resolution_never_falls_back_to_path</code> |
| [test_runtime_assets.py](../../tests/task/test_runtime_assets.py) | 回归测试，检查 runtime assets 的行为。<br><code>synthetic_runtime_assets_load_through_public_interface</code>, <code>runtime_assets_reject_corpus_ids_outside_registry</code>, <code>runtime_corpus_is_optional</code> |

## tests/training

| 文件 | 作用 |
| --- | --- |
| [test_common.py](../../tests/training/test_common.py) | 回归测试，检查 common 的行为。<br>Synthetic tests for the shared source-seeded candidate policy.<br><code>same_source_id_yields_the_same_ordering</code>, <code>different_source_ids_can_yield_different_orderings</code>, <code>ground_truth_always_present_and_exactly_five_unique</code>, <code>bundle_is_a_permutation_of_the_gt_first_slots</code>, <code>ground_truth_position_is_not_fixed_at_one</code>, <code>all_five_positions_appear_across_large_synthetic_id_set</code> |
| [test_mixture.py](../../tests/training/test_mixture.py) | 回归测试，检查 mixture 的行为。<br>Formal shougang passthrough mixture tests.<br><code>sft_mixture_is_singleton_passthrough_and_keeps_pairs</code>, <code>formal_rl_mixture_projects_stage1_without_replication</code>, <code>mixture_is_input_order_independent_and_does_not_mutate_sources</code>, <code>mixture_rejects_nonformal_dataset_inputs</code>, <code>cli_atomically_publishes_singleton_mixture_release</code>, <code>cli_requires_exactly_one_shougang_input</code> |

## tests/verl_patches/fixtures/wheel

| 文件 | 作用 |
| --- | --- |
| [agent_loop.py](../../tests/verl_patches/fixtures/wheel/agent_loop.py) | 在预算内反复读取观测、选择一次工具调用、执行并记录状态，直到终止。<br>Agent framework for multi-turn rollout and agentic reinforcement learning. - AgentLoopBase: coroutine based abstract base class for agent loop. - SingleTurnAgentLoop: single turn agent loop. - ToolAgentLoop: ReAct agent loop with tool calling, with user defined tools. - AgentLoopWorker: worker class for running agent loop coroutines in parallel. -…<br><code>AgentLoopMetrics</code>, <code>AgentLoopOutput</code>, <code>DictConfigWrap</code>, <code>ToolListWrap</code>, <code>AgentLoopBase</code>, <code>register</code> |
| [chat_template.py](../../tests/verl_patches/fixtures/wheel/chat_template.py) | 处理多轮会话的系统提示、分隔符和模型输入模板。<br><code>initialize_system_prompt</code>, <code>initialize_turn_separator</code>, <code>extract_system_prompt_and_generation</code>, <code>apply_chat_template</code> |
| [losses.py](../../tests/verl_patches/fixtures/wheel/losses.py) | 实现监督学习或策略学习使用的损失函数。<br><code>sft_loss</code>, <code>ppo_loss</code>, <code>value_loss</code> |
| [multiturn_sft_dataset.py](../../tests/verl_patches/fixtures/wheel/multiturn_sft_dataset.py) | 把多轮对话编码为 SFT 输入并标记参与损失计算的 token。<br>Multi-turn SFT dataset that supports training on conversation data with multiple turns<br><code>once</code>, <code>print_assembled_message</code>, <code>MultiTurnSFTDataset</code> |

## tests/verl_patches

| 文件 | 作用 |
| --- | --- |
| [test_loss_mask_behavior.py](../../tests/verl_patches/test_loss_mask_behavior.py) | 回归测试，检查 loss mask behavior 的行为。<br>CPU behavior guards for the patched VeRL multiturn SFT loss masks.<br><code>multiturn_role_loss_mask_matrix_and_answer_spans</code>, <code>answer_mask_anchors_terminal_content_after_reasoning_collision</code>, <code>answer_mask_identical_json_in_reasoning_stays_1x</code>, <code>answer_mask_ambiguous_identical_delta_fails_closed</code>, <code>answer_mask_truncated_terminal_value_fails_closed</code>, <code>sft_loss_uses_scheme_c_answer_mask_weight_once</code> |
| [test_loss_mask_collection.py](../../tests/verl_patches/test_loss_mask_collection.py) | 回归测试，检查 loss mask collection 的行为。<br>Local collection-order guards for ``test_loss_mask_behavior.py``.<br><code>missing_verl_metadata_skips_before_torch_import</code>, <code>wrong_verl_version_fails_fast_at_collection</code> |
| [test_patch_inventory.py](../../tests/verl_patches/test_patch_inventory.py) | 回归测试，检查 patch inventory 的行为。<br>Patch-bundle inventory tests (local, no verl/torch required).<br><code>patch_files_exist_and_are_wellformed</code>, <code>patch_sha256_matches_readme_table</code>, <code>apply_reproduces_installed_sha256</code>, <code>patch_paths_match_readme_and_scripts</code>, <code>apply_script_fresh_patch_idempotent_rerun_and_refuse</code> |
