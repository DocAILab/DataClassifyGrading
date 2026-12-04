# 训练、推理与评估入口

[返回主线代码索引](README.md)

## research/finance_m9

| 源文件 | 作用 |
| --- | --- |
| [base_contracts.py](../../research/finance_m9/base_contracts.py) | 规定检索与分类两类请求和回答的结构，组织候选和可引用的证据。 |
| [batch_plan.py](../../research/finance_m9/batch_plan.py) | 给不同长度样本安排训练批次，计算累积梯度时的损失分母。 |
| [episode.py](../../research/finance_m9/episode.py) | 将一个字段放入原生环境，执行规划和工具调用，记录终止原因、最终结果和调用数。 |
| [grpo.py](../../research/finance_m9/grpo.py) | 对同组采样计算相对优势，反向传播并更新 Planner。 |
| [grpo_math.py](../../research/finance_m9/grpo_math.py) | 实现策略训练所需的概率、优势或梯度更新计算。 |
| [hybrid_cache13.py](../../research/finance_m9/hybrid_cache13.py) | 为混合注意力模型决定缓存预取位置和生成选项。 |
| [model.py](../../research/finance_m9/model.py) | 加载 Qwen 基座和 LoRA，根据当前步骤切换权重，执行排序或生成回答。 |
| [native_assets.py](../../research/finance_m9/native_assets.py) | 检查每个依赖文件的 SHA-256，在临时目录还原 M9 控制器需要的导入路径和字段查询范围。 |
| [native_projection.py](../../research/finance_m9/native_projection.py) | 将一组公开字段转成执行环境需要的案例、研究配置及可查询范围。 |
| [native_rank_input.py](../../research/finance_m9/native_rank_input.py) | 从本次检索请求已取得的事实构造排序提示，并把候选序列封装为工具响应。 |
| [partial_contract.py](../../research/finance_m9/partial_contract.py) | 构造候选分类提示，编码指定选项；输入超出长度限制时报告错误。 |
| [planner_data.py](../../research/finance_m9/planner_data.py) | 校验教师给出的程序结构，将 Planner 的目标回复编码成训练词元。 |
| [policy_math.py](../../research/finance_m9/policy_math.py) | 实现策略训练所需的概率、优势或梯度更新计算。 |
| [rank_contract.py](../../research/finance_m9/rank_contract.py) | 把候选 ID 的 token 序列编成前缀树，累加各步对数概率并给出完整名次和前五名。 |
| [resident_input_contract.py](../../research/finance_m9/resident_input_contract.py) | 清理原始元数据，投影为允许提供给模型的字段并计算摘要。 |
| [resource_policy12.py](../../research/finance_m9/resource_policy12.py) | 按上下文长度设置解码及缓存资源参数，超出可用预算时报告错误。 |
| [retrieval_input_contract.py](../../research/finance_m9/retrieval_input_contract.py) | 将当前可见的类别说明放入检索或分类请求。 |
| [routing.py](../../research/finance_m9/routing.py) | 把流程阶段映射到要启用的适配器，例如规划使用 Planner 权重。 |
| [run.py](../../research/finance_m9/run.py) | M9 命令行总入口。evaluate 读入字段并生成预测，--skill-sft 启用已发布的分类策略，train-rl 启动 Planner GRPO。 |
| [teacher_checkpoint.py](../../research/finance_m9/teacher_checkpoint.py) | 在优化器完成更新后保存训练状态，支持从更新边界恢复。 |
| [teacher_memory.py](../../research/finance_m9/teacher_memory.py) | 控制长教师示范在监督训练时的临时 GPU 内存占用。 |
| [test_mainline.py](../../research/finance_m9/test_mainline.py) | 用合成字段和小模型验证原生流程、异常处理与 Planner 梯度更新等主线行为。 |
| [train_sft.py](../../research/finance_m9/train_sft.py) | 使用教师示范训练 Planner，或使用分类数据训练基础 Skill，并保存 LoRA 权重及训练记录。 |

## research/finance_m9/skill_sft

| 源文件 | 作用 |
| --- | --- |
| [policy.py](../../research/finance_m9/skill_sft/policy.py) | 推理时优先比较前两项。股票 C004 第一、机构交易 C011 第二时才切换专门分类器；回答或证据未通过检查且预算允许时重看五项。 |
| [prepare_test.py](../../research/finance_m9/skill_sft/prepare_test.py) | 从官方金融 TEST 原文件按发布清单重建 107 和 310 个字段的两个查表上下文。 |
| [test_policy.py](../../research/finance_m9/skill_sft/test_policy.py) | 用模拟分类器验证候选顺序、证据引用、预算和五项回退是否触发预期的模型调用。 |
| [train_ranker.py](../../research/finance_m9/skill_sft/train_ranker.py) | 从 Scale1169 继续训练。使用债券与机构交易的成对证据及其他类别样本，保存供排序使用的 LoRA。 |
| [train_stock.py](../../research/finance_m9/skill_sft/train_stock.py) | 从 Scale1169 继续训练股票与机构交易分类器，同一对候选用两种顺序呈现，监督类别和原文引用。 |
| [verify.py](../../research/finance_m9/skill_sft/verify.py) | 读取发布的 fields.csv，按字段同时核对类别和敏感等级，复算 VAL/TEST、各类别和各表得分，并校验权重及训练清单的 SHA-256。 |

## research/finance_m9/teacher200

| 源文件 | 作用 |
| --- | --- |
| [archive_run.py](../../research/finance_m9/teacher200/archive_run.py) | 收集已完成的 GPU 实验产物，并按冻结的参考答案离线计分。 |
| [fetch_artifacts.py](../../research/finance_m9/teacher200/fetch_artifacts.py) | 下载或读取 Release 附件，验证 SHA-256 后安装评估记录或训练断点。 |

## research/finance_m9/teacher200/rl

| 源文件 | 作用 |
| --- | --- |
| [campaign.py](../../research/finance_m9/teacher200/rl/campaign.py) | 调度 Planner 在线 GRPO 的采样、更新和检查点保存，支持中断恢复。 |
| [gpu_resources.py](../../research/finance_m9/teacher200/rl/gpu_resources.py) | 检查当前可见的 CUDA 设备，找出可投入训练的空闲卡。 |
| [parallel_replay.py](../../research/finance_m9/teacher200/rl/parallel_replay.py) | 把不同样本的反向传播分配到多卡，由训练进程按顺序汇总梯度。 |
| [prepare.py](../../research/finance_m9/teacher200/rl/prepare.py) | 在采样前固定 RL 训练、小测和按表留出的开发字段。 |
| [score.py](../../research/finance_m9/teacher200/rl/score.py) | 核对 RL 训练奖励与执行记录，在锁定的 Val422 上给入选 Planner 检查点计分。 |
| [skill_reward.py](../../research/finance_m9/teacher200/rl/skill_reward.py) | 在 TRAIN 回合完成后，按最终答案、检索名次与引用计算奖励。 |
| [verify_replay.py](../../research/finance_m9/teacher200/rl/verify_replay.py) | 用 CPU 小模型比较分片与连续梯度累积的参数更新。 |

## research/finance_m9/teacher200/sft

| 源文件 | 作用 |
| --- | --- |
| [evaluate_fields.py](../../research/finance_m9/teacher200/sft/evaluate_fields.py) | 运行学生 Planner 的逐字段推理，记录调用、执行轨迹和最终结果，供完整验证集评估使用。 |
| [export.py](../../research/finance_m9/teacher200/sft/export.py) | 从记录的教师请求和原生执行过程重建学生 Planner 的 SFT 监督消息。 |
| [full_eval.py](../../research/finance_m9/teacher200/sft/full_eval.py) | 调度学生模型在完整 Val422 上的推理，评估输入只含可见信息。 |
| [gpu_queue.py](../../research/finance_m9/teacher200/sft/gpu_queue.py) | 等待数据和 GPU 可用，启动并跟踪学生监督训练任务。 |
| [score_full.py](../../research/finance_m9/teacher200/sft/score_full.py) | 核对完整验证集的学生预测与原始记录，再计算逐字段及汇总指标。 |
| [verify_student.py](../../research/finance_m9/teacher200/sft/verify_student.py) | 在 CPU 重新加载训练后的学生适配器并执行前向核验。 |

## research/finance_m9/teacher200/teacher

| 源文件 | 作用 |
| --- | --- |
| [recollect.py](../../research/finance_m9/teacher200/teacher/recollect.py) | 核验教师运行时及字段输入，按指定训练字段的采集协议重新请求教师并评分。 |
