# 金融 M9 主线

[返回逐文件索引](README.md) · 本页共 53 个文件。

## research/finance_m9

| 文件 | 作用 |
| --- | --- |
| [base_contracts.py](../../research/finance_m9/base_contracts.py) | 规定检索与分类两类请求和回答的结构，组织候选和可引用的证据。<br>Fixed two-Skill development comparison; no reference labels in requests.<br><code>dumps</code>, <code>strict_json</code>, <code>evidence</code>, <code>make_search</code>, <code>make_classification</code>, <code>parse_retrieval</code> |
| [batch_plan.py](../../research/finance_m9/batch_plan.py) | 给不同长度样本安排训练批次，计算累积梯度时的损失分母。<br><code>make_batches</code>, <code>loss_divisor</code> |
| [episode.py](../../research/finance_m9/episode.py) | 将一个字段放入原生环境，执行规划和工具调用，记录终止原因、最终结果和调用数。<br>Public inputs and shared native M9 rollout for evaluation and training.<br><code>cohort</code>, <code>install_native</code>, <code>environment</code>, <code>run_episode</code> |

## research/finance_m9/full15/native

| 文件 | 作用 |
| --- | --- |
| [budget_runtime.py](../../research/finance_m9/full15/native/budget_runtime.py) | 给原生执行过程设置规划步数限制。<br>Keep native recovery/finalization unchanged, with an explicit planning limit.<br><code>build</code> |
| [budget_transform.py](../../research/finance_m9/full15/native/budget_transform.py) | 按冻结版本调整原生执行代码的预算约束，计算剩余可用步数。<br>Bounded budget-only adapter for the exact frozen native rollout.<br><code>supported_limit</code>, <code>rewrite_native_source</code>, <code>remaining_budget</code> |
| [dataflow.py](../../research/finance_m9/full15/native/dataflow.py) | 记录真正执行过的步骤之间的数据依赖和输出版本。<br>Versioned executed data dependencies, separate from semantic usefulness.<br><code>leaves</code>, <code>VersionedFlow</code> |
| [native_env.py](../../research/finance_m9/full15/native/native_env.py) | 包装原生环境，记录实际调用、参数绑定及对外可见的输出。<br>Instance-local instrumentation of exact native bindings and publications.<br><code>Recorder</code>, <code>Environment</code> |
| [recovery_runtime.py](../../research/finance_m9/full15/native/recovery_runtime.py) | 保存单个回合的恢复状态，处理格式反馈并复用已有观测。<br>Instance-only format feedback and transparent reuse of already published outputs.<br><code>digest</code>, <code>stage_of</code>, <code>RecoverySession</code> |
| [reward.py](../../research/finance_m9/full15/native/reward.py) | 在回合执行后计算可审计的结果和过程奖励，记录查询情况。<br>Three auditable episode rewards; labels are consumed only after rollout.<br><code>outcome</code>, <code>combine</code>, <code>QueryLedger</code> |
| [runtime.py](../../research/finance_m9/full15/native/runtime.py) | 用给定字段集合装配原生终止程序及其依赖。<br>Use the exact current termination program with only the metadata cohort changed.<br><code>build</code>, <code>prepare</code> |
| [support.py](../../research/finance_m9/full15/native/support.py) | 提供所在版本共享的路径、文件读写、摘要或模块加载函数。<br>New experiment paths; previous runtime and checkpoints are read-only.<br><code>raw</code>, <code>digest</code>, <code>sha</code>, <code>put</code>, <code>load</code>, <code>native</code> |
| [unresolved_guard_01.py](../../research/finance_m9/full15/native/unresolved_guard_01.py) | 当没有新业务证据、回合以未解决状态结束且符合条件时，把它记录成正式弃权。<br>Isolated experimental wrapper; does not alter frozen native code.<br><code>finish</code> |

## research/finance_m9/full15

| 文件 | 作用 |
| --- | --- |
| [prompt200.py](../../research/finance_m9/full15/prompt200.py) | 规定模型响应的序列化格式，供教师和学生的原生调用使用。<br>Response serialization instruction only; never change business content.<br><code>format_messages</code> |

## research/finance_m9

| 文件 | 作用 |
| --- | --- |
| [grpo.py](../../research/finance_m9/grpo.py) | 对同组采样计算相对优势，反向传播并更新 Planner。<br>On-policy Planner GRPO with a frozen fresh162 reference and M9 Skill routing.<br><code>references</code>, <code>weighted_turns</code>, <code>backward_turn</code>, <code>update</code>, <code>save</code>, <code>train</code> |
| [hybrid_cache13.py](../../research/finance_m9/hybrid_cache13.py) | 为混合注意力模型决定缓存预取位置和生成选项。<br>Instance-local full-attention-aware prefetch for a linear/full hybrid cache.<br><code>next_full_attention</code>, <code>cache_class</code>, <code>prepare_options</code> |
| [model.py](../../research/finance_m9/model.py) | 加载 Qwen 基座和 LoRA，根据当前步骤切换权重，执行排序或生成回答。<br>Shared M9 model routing. Only a sampled Planner turn produces a policy action.<br><code>GenerationTokenLimit</code>, <code>sha</code>, <code>verify_adapter</code>, <code>sft_identity</code>, <code>load_base</code>, <code>load_backend</code> |
| [native_assets.py](../../research/finance_m9/native_assets.py) | 把冻结的原生运行时文件组装到临时目录，按摘要检查依赖版本。<br>Assemble and verify the public files used by the native M9 controller.<br><code>read</code>, <code>prepare</code> |
| [native_projection.py](../../research/finance_m9/native_projection.py) | 将一组公开字段转成执行环境需要的案例、研究配置及可查询范围。<br><code>digest</code>, <code>build_public</code> |
| [native_rank_input.py](../../research/finance_m9/native_rank_input.py) | 从本次检索请求已取得的事实构造排序提示，并把候选序列封装为工具响应。<br>No filesystem/cohort access: convert only this native SEARCH request's acquired facts.<br><code>make_rank_messages</code>, <code>rank_reply</code> |
| [partial_contract.py](../../research/finance_m9/partial_contract.py) | 构造候选分类提示，编码指定选项；输入超出长度限制时报告错误。<br><code>OptionInputTooLong</code>, <code>make_decision</code>, <code>encode_option</code> |
| [rank_contract.py](../../research/finance_m9/rank_contract.py) | 把候选 ID 的 token 序列编成前缀树，累加各步对数概率并给出完整名次和前五名。<br>Exact public-candidate token trie; no reference labels or new business facts.<br><code>compile_trie</code>, <code>rank_options</code> |
| [resident_input_contract.py](../../research/finance_m9/resident_input_contract.py) | 清理原始元数据，投影为允许提供给模型的字段并计算摘要。<br><code>clean_metadata</code>, <code>digest</code>, <code>project_rows</code> |
| [resource_policy12.py](../../research/finance_m9/resource_policy12.py) | 按上下文长度设置解码及缓存资源参数，超出可用预算时报告错误。<br>Deterministic cache placement only; never edit token inputs or decoding budgets.<br><code>ContextBudgetExceeded</code>, <code>generation_options</code> |
| [retrieval_input_contract.py](../../research/finance_m9/retrieval_input_contract.py) | 将当前可见的类别说明放入检索或分类请求。<br><code>disclose_descriptions</code> |
| [routing.py](../../research/finance_m9/routing.py) | 把流程阶段映射到要启用的适配器，例如规划使用 Planner 权重。<br><code>adapter_route</code> |
| [run.py](../../research/finance_m9/run.py) | M9 命令行总入口。evaluate 读入字段并生成预测，--skill-sft 启用已发布的分类策略，train-rl 启动 Planner GRPO。<br>Run the single M9 evaluation or train its Planner with GRPO.<br><code>main</code> |

## research/finance_m9/skill_sft

| 文件 | 作用 |
| --- | --- |
| [policy.py](../../research/finance_m9/skill_sft/policy.py) | 推理时优先比较前两项。股票 C004 第一、机构交易 C011 第二时才切换专门分类器；回答或证据未通过检查且预算允许时重看五项。<br>Inference policy selected on Val422, using the two released Scale1169 continuations.<br><code>SkillSFT</code>, <code>install</code> |
| [prepare_test.py](../../research/finance_m9/skill_sft/prepare_test.py) | 从官方金融 TEST 原文件按发布清单重建 107 和 310 个字段的两个查表上下文。<br>Recreate the two public TEST lookup contexts from the official finance split.<br><code>prepare</code> |
| [test_policy.py](../../research/finance_m9/skill_sft/test_policy.py) | 用模拟分类器验证候选顺序、证据引用、预算和五项回退是否触发预期的模型调用。<br><code>order_and_citation_control_the_two_calls</code> |
| [train_ranker.py](../../research/finance_m9/skill_sft/train_ranker.py) | 从 Scale1169 继续训练。使用债券与机构交易的成对证据及其他类别样本，保存供排序使用的 LoRA。<br>Continue an installed LoRA on resident training rows with paired evidence.<br><code>read</code>, <code>digest</code>, <code>dump</code>, <code>train</code> |
| [train_stock.py](../../research/finance_m9/skill_sft/train_stock.py) | 从 Scale1169 继续训练股票与机构交易分类器，同一对候选用两种顺序呈现，监督类别和原文引用。<br>Continue the original final classifier on a balanced, two-order stock/trade task.<br><code>read</code>, <code>dump</code>, <code>sha</code>, <code>choose</code>, <code>main</code> |
| [verify.py](../../research/finance_m9/skill_sft/verify.py) | 读取发布的 fields.csv，按字段同时核对类别和敏感等级，复算 VAL/TEST、各类别和各表得分，并校验权重及训练清单的 SHA-256。<br>Recompute paired end-to-end scores from the released per-field results.<br><code>counts</code>, <code>verify</code> |

## research/finance_m9/teacher200

| 文件 | 作用 |
| --- | --- |
| [archive_run.py](../../research/finance_m9/teacher200/archive_run.py) | 收集已完成的 GPU 实验产物，并按冻结的参考答案离线计分。<br>Seal a completed GPU run, then score it offline using the frozen Val422 references.<br><code>read</code>, <code>write</code>, <code>finish</code> |
| [fetch_artifacts.py](../../research/finance_m9/teacher200/fetch_artifacts.py) | 下载或读取 Release 附件，验证 SHA-256 后安装评估记录或训练断点。<br>Install the published evidence and checkpoints with SHA-256 verification.<br><code>install</code> |

## research/finance_m9/teacher200/rl

| 文件 | 作用 |
| --- | --- |
| [campaign.py](../../research/finance_m9/teacher200/rl/campaign.py) | 调度 Planner 在线 GRPO 的采样、更新和检查点保存，支持中断恢复。<br>On-policy M9 campaign. Every sample and every optimizer boundary is restartable.<br><code>digest</code>, <code>read</code>, <code>write</code>, <code>lock</code>, <code>jobs</code>, <code>folder</code> |
| [gpu_resources.py](../../research/finance_m9/teacher200/rl/gpu_resources.py) | 检查当前可见的 CUDA 设备，找出可投入训练的空闲卡。<br>Find idle CUDA devices while respecting the caller's visible-device list.<br><code>idle</code> |
| [parallel_replay.py](../../research/finance_m9/teacher200/rl/parallel_replay.py) | 把不同样本的反向传播分配到多卡，由训练进程按顺序汇总梯度。<br>Distribute independent backward passes; one trainer accumulates them in sample order.<br><code>shard_root</code>, <code>compute</code>, <code>helpers</code>, <code>apply</code> |
| [prepare.py](../../research/finance_m9/teacher200/rl/prepare.py) | 在采样前固定 RL 训练、小测和按表留出的开发字段。<br>Pin the training, smoke and table-held-out development fields before sampling.<br><code>read</code>, <code>order</code>, <code>balanced</code>, <code>main</code> |
| [score.py](../../research/finance_m9/teacher200/rl/score.py) | 核对 RL 训练奖励与执行记录，在锁定的 Val422 上给入选 Planner 检查点计分。<br>Verify rollout evidence and score the selected RL checkpoint on the locked Val422.<br><code>read</code>, <code>stats</code>, <code>report</code>, <code>verify_training_rewards</code>, <code>read_evidence</code>, <code>score_evidence</code> |
| [skill_reward.py](../../research/finance_m9/teacher200/rl/skill_reward.py) | 在 TRAIN 回合完成后，按最终答案、检索名次与引用计算奖励。<br>Score only native, completed TRAIN episodes after the Planner has finished.<br><code>skill_reward</code> |
| [verify_replay.py](../../research/finance_m9/teacher200/rl/verify_replay.py) | 用 CPU 小模型比较分片与连续梯度累积的参数更新。<br>CPU regression: sharded replay and uninterrupted accumulation make the same AdamW step.<br><code>Tiny</code>, <code>Backend</code>, <code>main</code> |

## research/finance_m9/teacher200/sft

| 文件 | 作用 |
| --- | --- |
| [eval_smoke.py](../../research/finance_m9/teacher200/sft/eval_smoke.py) | 小规模运行学生模型，记录预测、实际执行轨迹和模型调用。<br>Record the student M9 predictions, native traces and model calls.<br><code>write</code>, <code>evaluate</code> |
| [export.py](../../research/finance_m9/teacher200/sft/export.py) | 从记录的教师请求和原生执行过程重建学生 Planner 的 SFT 监督消息。<br>Rebuild the exact student supervision from recorded Planner requests and native traces.<br><code>compact</code>, <code>export</code> |
| [full_eval.py](../../research/finance_m9/teacher200/sft/full_eval.py) | 调度学生模型在完整 Val422 上的推理，评估输入只含可见信息。<br>Evaluate the student SFT policy on the complete, label-blind Val422 cohort.<br><code>read</code>, <code>digest</code>, <code>write</code>, <code>lock</code>, <code>sources</code>, <code>receipt</code> |
| [gpu_queue.py](../../research/finance_m9/teacher200/sft/gpu_queue.py) | 等待数据和 GPU 可用，启动并跟踪学生监督训练任务。<br>Single-job queue on aiss-3. Wait for an atomically published final dataset and an idle 6000.<br><code>status</code>, <code>lock</code>, <code>idle_cards</code>, <code>read_log</code>, <code>record_failure</code>, <code>activity</code> |
| [score_full.py](../../research/finance_m9/teacher200/sft/score_full.py) | 核对完整验证集的学生预测与原始记录，再计算逐字段及汇总指标。<br>Verify the 422 student predictions against their raw evidence, then score offline.<br><code>read</code>, <code>shape</code>, <code>retrieved_categories</code>, <code>verify_archive</code>, <code>report</code>, <code>main</code> |
| [verify_student.py](../../research/finance_m9/teacher200/sft/verify_student.py) | 在 CPU 重新加载训练后的学生适配器并执行前向核验。<br>Verify the finished checkpoint on CPU, including a fresh PEFT reload and forward pass.<br><code>read</code>, <code>digest</code>, <code>main</code> |

## research/finance_m9/teacher200/teacher

| 文件 | 作用 |
| --- | --- |
| [recollect.py](../../research/finance_m9/teacher200/teacher/recollect.py) | 按保留字段各自的采集协议重新请求教师回答。<br>Request fresh teacher replies under each retained field's recorded protocol.<br><code>main</code> |

## research/finance_m9

| 文件 | 作用 |
| --- | --- |
| [teacher_checkpoint.py](../../research/finance_m9/teacher_checkpoint.py) | 在优化器完成更新后保存训练状态，支持从更新边界恢复。<br>Keep one immutable recovery point per completed optimizer update.<br><code>hash_file</code>, <code>load_state</code>, <code>atomic_json</code>, <code>capture</code>, <code>save</code>, <code>resume</code> |
| [teacher_memory.py](../../research/finance_m9/teacher_memory.py) | 控制长教师示范在监督训练时的临时 GPU 内存占用。<br>Limit temporary GPU memory for long, unpadded Qwen3.5 teacher demonstrations.<br><code>bounded_rule</code>, <code>enable_bounded_delta</code> |
| [test_mainline.py](../../research/finance_m9/test_mainline.py) | 用合成字段和小模型验证原生流程、异常处理与 Planner 梯度更新等主线行为。<br>CPU regression checks for the one public M9 path, using synthetic metadata.<br><code>seven_step_program_shares_the_train_and_eval_route</code>, <code>insufficient_evidence_abstains</code>, <code>token_cap_preserves_sampled_actions_but_service_faults_raise</code>, <code>split_and_labels_are_checked_before_rollout</code>, <code>excessive_rank_input_uses_native_recovery</code>, <code>full_context_stops_without_truncation_or_invented_action</code> |
| [train_sft.py](../../research/finance_m9/train_sft.py) | 在 M9 基座上按指定组件准备监督样本、更新 LoRA 并保存训练结果。<br>Train either of the two M9 adapters from the original Qwen base.<br><code>planner_contract</code>, <code>planner_examples</code>, <code>teacher_examples</code>, <code>skill_examples</code>, <code>main</code> |

## research/finance_m9/val422

| 文件 | 作用 |
| --- | --- |
| [verify.py](../../research/finance_m9/val422/verify.py) | 检查已发布 Val422 输入、参考标签和关联评估产物的一致性。<br>Rescore both Val422 runs from their predictions and separate reference labels.<br><code>read</code>, <code>verify_scores</code>, <code>main</code> |
