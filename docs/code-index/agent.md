# 通用 Agent 与训练数据处理

[返回逐文件索引](README.md) · 本页共 30 个文件。

## src/agent

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../src/agent/__init__.py) | 初始化 Python 包。<br>Data-classification task, evaluation, and post-training adapters. |

## src/agent/evaluation

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../src/agent/evaluation/__init__.py) | 初始化 Python 包。<br>Reusable evaluation interfaces for SFT tests and future RL rewards. |
| [classification.py](../../src/agent/evaluation/classification.py) | 组织两阶段分类结果和相关指标的计算。<br>Algorithm-independent evaluation for two-stage leaf classification.<br><code>Stage1Evaluation</code>, <code>Stage2Evaluation</code>, <code>evaluate_stage1</code>, <code>evaluate_stage1_choices</code>, <code>evaluate_stage2</code>, <code>evaluate_stage2_choices</code> |

## src/agent

| 文件 | 作用 |
| --- | --- |
| [hashing.py](../../src/agent/hashing.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Stable file hashing shared across pipeline layers (reports, lineage).<br><code>sha256_file</code> |
| [release_policy.py](../../src/agent/release_policy.py) | 定义发布数据的范围或载入发布版输入。<br>Single source of truth for the formal training-release scope. |

## src/agent/task

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../src/agent/task/__init__.py) | 初始化 Python 包。<br>Algorithm-independent contracts and prompts for leaf classification. |
| [assets.py](../../src/agent/task/assets.py) | 准备字段分类或工具执行所需的目录、条目及接口说明。<br>Runtime-local classification asset loading.<br><code>load_corpus_categories</code>, <code>ClassificationAssets</code> |
| [canonical_builder.py](../../src/agent/task/canonical_builder.py) | 构建后续训练或评估所需的规范化数据。<br>Canonical dataset construction: resolve every processed record against the runtime-supplied LeafRegistry and emit the canonical contract (schema v2).<br><code>load_processed_records</code>, <code>load_corpus_categories_file</code>, <code>resolve_record</code>, <code>CanonicalBuildResult</code>, <code>prepare_canonical_dataset</code>, <code>write_canonical_dataset</code> |
| [contracts.py](../../src/agent/task/contracts.py) | 检查相应阶段的数据、动作或运行条件是否符合协议。<br>Task and leaf-category contracts used by classification and training.<br><code>LeafCategory</code>, <code>GradingConfig</code>, <code>GradedTaskContext</code>, <code>CorpusCategory</code>, <code>SampleTarget</code>, <code>LeafRegistry</code> |
| [dataset_config.py](../../src/agent/task/dataset_config.py) | 定义、读取或验证此训练任务的数据集及配置。<br>Runtime-loaded configuration for canonical target resolution.<br><code>DatasetConfig</code>, <code>load_dataset_configs</code> |
| [grading_manifest.py](../../src/agent/task/grading_manifest.py) | 读取并验证数据集对应的分级标准清单。<br>Verified grading standard manifest for the formal shougang release.<br><code>DatasetGradingManifest</code> |
| [identity.py](../../src/agent/task/identity.py) | 保存或核对当前版本及对象的身份信息，以便复现。<br>Deterministic category-identity helpers for the canonical contract.<br><code>stable_record_id</code>, <code>validate_record_id</code>, <code>compact</code>, <code>qualified_category_id</code>, <code>code_leaf_map</code>, <code>leaf_registry_from_corpus</code> |
| [parser.py](../../src/agent/task/parser.py) | 严格解析模型给出的选项或结构化响应。<br>Strict parsers for model outputs in the two-stage classification task.<br><code>PredictionFormatError</code>, <code>ParseResult</code>, <code>Stage1Output</code>, <code>Stage2Output</code>, <code>parse_stage1_output</code>, <code>parse_stage2_output</code> |
| [prompt_choices.py](../../src/agent/task/prompt_choices.py) | 处理模型实际接收的消息、候选或响应格式。<br>Prompt-facing adapter between canonical category_ids and LLM action ids.<br><code>PromptChoiceError</code>, <code>PromptChoice</code>, <code>PromptChoiceRegistry</code>, <code>encode_stage2_answer</code>, <code>decode_stage2_answer</code> |
| [prompts.py](../../src/agent/task/prompts.py) | 构造分类任务各阶段使用的模型提示。<br>Deterministic two-stage HF-message prompts for leaf classification.<br><code>Prompt</code>, <code>build_stage1_prompt</code>, <code>build_stage2_prompt</code>, <code>stage1_answer</code>, <code>stage2_answer</code> |
| [resolver.py](../../src/agent/task/resolver.py) | 把原始分类标签解析到统一类别体系。<br>Target resolver interface and the deterministic classification resolver.<br><code>ResolutionStatus</code>, <code>ResolutionResult</code>, <code>TargetResolver</code>, <code>ClassificationTargetResolver</code>, <code>resolve_all</code> |

## src/agent/training

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../src/agent/training/__init__.py) | 初始化 Python 包。<br>Algorithm-specific adapters for post-training. |
| [common.py](../../src/agent/training/common.py) | 处理本目录共享的文件记录、读写或一致性核查。<br>Shared helpers for training dataset adapters (SFT and RL).<br><code>canonical_target</code>, <code>build_candidates</code>, <code>require_corpus</code>, <code>require_corpus_covers_registry</code> |
| [input_audit.py](../../src/agent/training/input_audit.py) | 检查模型实际可见的输入，以及输入与任务目标之间的冲突。<br>Prompt-identifiability audit for the formal field-only task.<br><code>normalize_field_name</code>, <code>audit_prompt_target_conflicts</code>, <code>require_identifiable_prompts</code>, <code>audit_prompt_target_bundle</code>, <code>require_identifiable_prompt_bundle</code> |
| [mixture.py](../../src/agent/training/mixture.py) | 按规定的采样和数据范围组成训练混合数据。<br>Deterministic materialization for the formal shougang VeRL release.<br><code>MixtureResult</code>, <code>build_sqrt_mixture</code> |

## src/agent/training/rl

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../src/agent/training/rl/__init__.py) | 初始化 Python 包。<br>Unified RL data, parser and reward contracts for the two-stage task. |
| [cascade.py](../../src/agent/training/rl/cascade.py) | 在分阶段决策过程中传递前一步的候选和观测，组织后续推理或训练。<br>Testable direct-cascade rollout and RLOO contracts.<br><code>CascadeConfig</code>, <code>CascadeSource</code>, <code>RolloutResponse</code>, <code>normalize_rollout</code>, <code>ResponseSegment</code>, <code>Stage1Outcome</code> |
| [dataset.py](../../src/agent/training/rl/dataset.py) | 定义、读取或验证此训练任务的数据集及配置。<br>Exporter and validator for the VeRL 0.9 native-tool RL parquet.<br><code>load_json_records</code>, <code>export_rl_dataset</code>, <code>validate_rl_row</code>, <code>validate_rl_dataset</code> |
| [native_tools.py](../../src/agent/training/rl/native_tools.py) | 接入或核对原生执行环境中的模型和工具行为。<br>Deterministic category tools for native Qwen3.5 tool trajectories.<br><code>CategoryToolEnvironment</code>, <code>FinalToolAnswer</code>, <code>parse_final_tool_answer</code>, <code>exact_tool_reward</code> |
| [reward.py](../../src/agent/training/rl/reward.py) | 根据回合结果及该实验定义的过程信号计算奖励。<br>Shared task reward for the two-stage classification task.<br><code>RewardConfig</code>, <code>RewardResult</code>, <code>reward_for_parse_result</code>, <code>reward_stage1</code>, <code>reward_stage2</code>, <code>reward_for_choice_result</code> |
| [sample.py](../../src/agent/training/rl/sample.py) | 构造强化学习所需的样本和相应消息。<br>RL source-pair builder with a native-tool runtime episode.<br><code>RlMessage</code>, <code>RewardMeta</code>, <code>RlSample</code>, <code>render_catalog_index</code>, <code>build_native_tool_prompt</code>, <code>visible_metadata</code> |

## src/agent/training/sft

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../src/agent/training/sft/__init__.py) | 初始化 Python 包。<br>SFT dataset export, validation, and token-budget inspection. |
| [dataset.py](../../src/agent/training/sft/dataset.py) | 定义、读取或验证此训练任务的数据集及配置。<br>Exporter and validator for the VeRL SFT messages parquet baseline.<br><code>load_json_records</code>, <code>export_sft_dataset</code>, <code>validate_sft_dataset</code> |
| [token_budget.py](../../src/agent/training/sft/token_budget.py) | 按本文件处理的资源类型计算、检查或分配预算。<br>Model-specific token-budget inspection for exported SFT messages.<br><code>inspect_token_budget</code> |
| [tool_trajectories.py](../../src/agent/training/sft/tool_trajectories.py) | 生成和验证用于微调的工具调用轨迹。<br>Deterministic tool-trajectory SFT dataset generator and validator.<br><code>ThinkGenerator</code>, <code>MockThinkGenerator</code>, <code>FileThinkGenerator</code>, <code>estimate_think_tokens</code>, <code>select_trajectory_class</code>, <code>build_tool_trajectory_prompt</code> |
