# 预处理、训练与评估脚本

[返回逐文件索引](README.md) · 本页共 44 个文件。

## script

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../script/__init__.py) | 标记该目录为可导入的 Python 包。<br>Project scripts exposed as importable Python modules. |

## script/analysis

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../script/analysis/__init__.py) | 标记该目录为可导入的 Python 包。<br>Runtime-safe aggregate audits (never print production record contents). |
| [aggregate_joint_metrics.py](../../script/analysis/aggregate_joint_metrics.py) | 汇总预测指标并比较联合正确等任务结果。<br>Summarize formal shougang EM and composite pair Macro-F1.<br><code>aggregate_reports</code>, <code>main</code> |
| [audit_prompt_conflicts.py](../../script/analysis/audit_prompt_conflicts.py) | 检查模型实际可见的输入，以及输入与任务目标之间的冲突。<br>Audit whether formal shougang field-only prompts identify leaf+data_level.<br><code>main</code> |

## script/canonical

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../script/canonical/__init__.py) | 标记该目录为可导入的 Python 包。<br>Canonical contract layer construction (runtime-configured, generic). |
| [build.py](../../script/canonical/build.py) | 构建后续训练或评估所需的规范化数据。<br>Build the canonical contract layer from processed records.<br><code>parse_args</code>, <code>main</code> |
| [split.py](../../script/canonical/split.py) | 按定义的约束将记录划分为训练和评估集合。<br>Deterministic, resolution-aware splitting of the canonical contract layer.<br><code>ensure_train_coverage</code>, <code>prepare_split</code>, <code>write_split</code>, <code>parse_args</code>, <code>main</code> |

## script/corpus

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../script/corpus/__init__.py) | 初始化 Python 包。<br>Corpus construction utilities for local classification assets. |

## script/preprocessing

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../script/preprocessing/__init__.py) | 初始化 Python 包。<br>Reusable data preprocessing utilities. |
| [cli.py](../../script/preprocessing/cli.py) | 提供该包的命令行入口，将参数交给对应执行函数。<br>Generic CLI for tabular preprocessing and processed-layer splitting.<br><code>main</code> |
| [migrate_ids.py](../../script/preprocessing/migrate_ids.py) | 将已有数据记录迁移到统一且可追踪的标识。<br>Auditably migrate processed JSON records to the stable UUID5 identity.<br><code>migrate_processed_ids</code>, <code>main</code> |
| [processor.py](../../script/preprocessing/processor.py) | 将表格元数据及映射清洗成分类任务的标准 JSON 记录。<br>Convert tabular metadata into the normalized classification JSON format.<br><code>read_data</code>, <code>load_mapping</code>, <code>clean_text</code>, <code>detect_trailing_code</code>, <code>normalize_label</code>, <code>clean_label</code> |
| [split.py](../../script/preprocessing/split.py) | 按定义的约束将记录划分为训练和评估集合。<br>Deterministic random or group-aware dataset splitting.<br><code>build_split_report</code>, <code>stratified_split</code>, <code>group_split</code>, <code>canonical_record_order</code>, <code>split_dataset</code> |

## script/verl

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../script/verl/__init__.py) | 标记该目录为可导入的 Python 包。<br>Repository-owned adapters for the external VeRL dependency. |

## script/verl/common

| 文件 | 作用 |
| --- | --- |
| [build_mixture.py](../../script/verl/common/build_mixture.py) | 构建后续训练或评估所需的规范化数据。<br>Publish the formal deterministic shougang VeRL release.<br><code>main</code> |
| [create_env.sh](../../script/verl/common/create_env.sh) | 准备运行 VeRL 训练所需的软件环境。 |
| [install_flash_attn.sh](../../script/verl/common/install_flash_attn.sh) | 安装训练环境使用的 FlashAttention。 |

## script/verl/common/patches

| 文件 | 作用 |
| --- | --- |
| [apply_verl_patches.sh](../../script/verl/common/patches/apply_verl_patches.sh) | 将仓库内的补丁应用到指定版本的 VeRL。 |
| [verify_verl_patches.sh](../../script/verl/common/patches/verify_verl_patches.sh) | 检查 VeRL 补丁是否存在并符合指定版本。 |

## script/verl/common/patches/verl-0.9.0

| 文件 | 作用 |
| --- | --- |
| [agent_loop-debug.patch](../../script/verl/common/patches/verl-0.9.0/agent_loop-debug.patch) | 给 VeRL 的 AgentLoop 增加调试记录。 |
| [chat_template-system-first.patch](../../script/verl/common/patches/verl-0.9.0/chat_template-system-first.patch) | 调整聊天模板对首条系统消息的处理。 |
| [losses-scheme-c.patch](../../script/verl/common/patches/verl-0.9.0/losses-scheme-c.patch) | 修改 VeRL 的损失计算以支持该训练方案。 |
| [multiturn_sft_dataset-prefix-diff-answer-mask.patch](../../script/verl/common/patches/verl-0.9.0/multiturn_sft_dataset-prefix-diff-answer-mask.patch) | 修改多轮 SFT 的回答掩码，根据前缀差异定位参与训练的 token。 |

## script/verl/common

| 文件 | 作用 |
| --- | --- |
| [record_environment.py](../../script/verl/common/record_environment.py) | 记录模型断点或运行环境的可验证信息。<br>Record the selected training Python/CUDA environment without secrets.<br><code>collect_environment</code>, <code>main</code> |

## script/verl/rl

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../script/verl/rl/__init__.py) | 初始化 Python 包。<br>VeRL RL data, parser and reward contract adapters (stage 4A). |
| [cascade_agent_loop.py](../../script/verl/rl/cascade_agent_loop.py) | 在分阶段决策过程中传递前一步的候选和观测，组织后续推理或训练。<br>VeRL 0.9 native-tool AgentLoop for the formal shougang trajectory.<br><code>final_policy_token_ids</code> |
| [evaluate_native_tool_loop.py](../../script/verl/rl/evaluate_native_tool_loop.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。<br>Inference-only native-tool rollout gate for a merged HF checkpoint.<br><code>NativeEpisode</code>, <code>normalize_episode_row</code>, <code>aggregate_gate</code>, <code>main</code> |
| [export.py](../../script/verl/rl/export.py) | 将此目录的原始记录转换成下一训练或发布步骤所需的数据。<br>Publish a validated per-dataset RL source release atomically.<br><code>parse_args</code>, <code>main</code> |
| [native_tools.py](../../script/verl/rl/native_tools.py) | 接入或核对原生执行环境中的模型和工具行为。<br>VeRL function-tool adapters for the deterministic category environment.<br><code>search_categories</code>, <code>get_category_details</code>, <code>get_category_examples</code>, <code>browse_categories</code> |
| [rloo_experiment.py](../../script/verl/rl/rloo_experiment.py) | 配置并启动使用 RLOO 的 VeRL 实验。<br>Standalone VeRL v0.9.0 native-tool RLOO experiment adapter.<br><code>RlooExperimentConfig</code>, <code>sqrt_sampling_probabilities</code>, <code>build_validation_command</code>, <code>build_verl_command</code>, <code>validate_preflight</code>, <code>write_run_manifest</code> |
| [validate.py](../../script/verl/rl/validate.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>CLI for validating exported VeRL RL parquet files.<br><code>parse_args</code>, <code>main</code> |
| [validate_cascade.py](../../script/verl/rl/validate_cascade.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>Validate the formal shougang-only Stage1-only cascade release.<br><code>expected_passthrough_materialization</code>, <code>expected_sqrt_materialization</code>, <code>validate_cascade_release</code>, <code>main</code> |

## script/verl/sft

| 文件 | 作用 |
| --- | --- |
| [__init__.py](../../script/verl/sft/__init__.py) | 标记该目录为可导入的 Python 包。<br>Command-line entrypoints for VeRL SFT workflows. |
| [check_token_budget.py](../../script/verl/sft/check_token_budget.py) | 按本文件处理的资源类型计算、检查或分配预算。<br>Check exported SFT message lengths with a model's real chat template.<br><code>parse_args</code>, <code>main</code> |
| [evaluate_true_e2e.py](../../script/verl/sft/evaluate_true_e2e.py) | 在指定数据或运行配置上执行评估，收集预测或比较结果。<br>End-to-end evaluator for the two-stage choice-protocol task.<br><code>E2EOutcome</code>, <code>run_one</code>, <code>aggregate_true_e2e</code>, <code>main</code> |
| [export.py](../../script/verl/sft/export.py) | 将此目录的原始记录转换成下一训练或发布步骤所需的数据。<br>CLI for exporting canonical dataset records to a published VeRL SFT release.<br><code>parse_args</code>, <code>main</code> |
| [export_tool_trajectories.py](../../script/verl/sft/export_tool_trajectories.py) | 导出训练数据或已格式化的工具轨迹。<br>CLI for exporting canonical records to a published tool-trajectory SFT release.<br><code>parse_args</code>, <code>main</code> |
| [merge_lora_checkpoint.py](../../script/verl/sft/merge_lora_checkpoint.py) | 将训练的 LoRA 断点合并为可单独加载的模型。<br>Merge a verified single-rank VeRL LoRA checkpoint into a standalone HF model.<br><code>discover_single_rank_checkpoint</code>, <code>lora_spec</code>, <code>require_new_output_dir</code>, <code>main</code> |
| [prompt_stats.py](../../script/verl/sft/prompt_stats.py) | 统计提示或工具轨迹的长度、token 数等特征。<br>Stage-1/Stage-2 prompt length statistics for exported SFT parquet.<br><code>inspect_prompt_lengths</code>, <code>main</code> |
| [record_checkpoint.py](../../script/verl/sft/record_checkpoint.py) | 记录模型断点或运行环境的可验证信息。<br>Release and verify the shougang merged HF model used as the RL reference.<br><code>tree_hash</code>, <code>build_provenance</code>, <code>verify_reference_provenance</code>, <code>parse_args</code>, <code>main</code> |
| [run.sh](../../script/verl/sft/run.sh) | 从 shell 启动 VeRL SFT 训练，传入数据、模型和运行参数。 |
| [smoke.sh](../../script/verl/sft/smoke.sh) | 运行当前阶段的小规模验证，记录能否正常完成。 |
| [tool_trajectory_stats.py](../../script/verl/sft/tool_trajectory_stats.py) | 统计提示或工具轨迹的长度、token 数等特征。<br>Tool-trajectory SFT rendering snapshot and token-budget inspection.<br><code>inspect_tool_trajectory_stats</code>, <code>main</code> |
| [validate.py](../../script/verl/sft/validate.py) | 检查数据、程序或分阶段执行结果是否符合对应协议。<br>CLI for validating VeRL SFT parquet and explicit contracts.<br><code>parse_args</code>, <code>main</code> |
