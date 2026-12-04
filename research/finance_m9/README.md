# 金融分类分级训练主线（M9）

[M9 逐文件索引](../../docs/code-index/finance-m9.md)按目录列出本模块 53 个代码文件的职责、主要函数和源码入口。教师采集、历史 RL、通用训练脚本等目录见[全仓库索引](../../docs/code-index/README.md)。

使用 `run.py evaluate --skill-sft` 可运行入选的分类 Skill SFT 方案。其 Val422 联合正确为 **260/422**，具名 TEST 为 **284/417**。[训练、推理与分项成绩](skill_sft/README.md)

一个字段进来时，规划器先看到字段名，再决定要查哪些元数据。检索模块从 12 个金融类别中选出 5 个候选，分类器根据已经查到的证据选择类别并给出引用。控制器检查引用和终止条件，按选中标准条目给出等级。证据不足时，流程可以弃权。

本轮发布的成绩使用 Teacher200 **SFT Planner**。在同一个 Qwen3.5-9B 基座上，程序按步骤选用四套 LoRA：Teacher200 负责规划，续训的排序器排列候选，Scale1169 负责常规分类，股票与机构交易分类器负责一种特定的候选顺序。分支另收录了对 Planner 做 GRPO 的对照实验。

M9 和新采集的教师共用[查表工具](../finance_teacher/runtime/collector/dsl_table_tools.py)。在单一逻辑数据库内，已取得的表名可以定位同表其他字段。查字段名只返回名称，查询选中的字段或完整表上下文后才能取得相应描述。表名缺失时无同表结果。若多个已知数据库出现同名表，工具用数据库名消除歧义。

复核实验可直接使用仓库内的 [Val422 输入、参考标签、逐字段评分和 nontraining 运行配置](val422/README.md)。其中也提供了 422 个字段的实际首计划，方便核对固定流程对照的设计。

## 当前训练与评估入口

[Teacher200 SFT → Planner GRPO](teacher200/README.md) 给出本次主线的代码、字段划分、环境、训练命令、权重与 Val422 报告。Planner 用 200 个教师字段导出的 201 条示范训练，分类 Skill 使用冻结的 Scale1169。RL 采用结果、检索、引用三项奖励，权重分别为 1、0.12、0.02。

| 模块 | 输入、作用与输出 | 代码与材料 |
| --- | --- | --- |
| 教师示范 | 教师在训练字段上查证并执行程序。导出器从 200 个入选字段中提取 201 条监督示范，供学生学习如何安排步骤。 | [教师运行时](../finance_teacher/README.md) · [示范导出](teacher200/sft/export.py) |
| Planner SFT | 学生用教师示范学习规划。推理时读入字段名和已取得的证据，决定下一步查表、检索类别或调用分类器。 | [学生训练](train_sft.py) · [训练断点](teacher_checkpoint.py) · [Teacher200 权重](teacher200/weights/sft/) |
| 查表工具与执行环境 | 执行 Planner 发出的查询，按字段名或表名返回允许查看的元数据，把查询结果交给下一步。 | [查表工具](../finance_teacher/runtime/collector/dsl_table_tools.py) · [执行流程](episode.py) |
| 类别排序 Skill | 根据已取得的字段和表信息，对 12 个标准类别打分，返回前 5 个；入选方案优先比较前 2 个。 | [排序训练](skill_sft/train_ranker.py) · [排序模型调用](model.py) |
| 分类 Skill | Scale1169 根据候选和证据选类别、给原文引用。当且仅当两个选项依次为股票 C004、机构交易 C011 时，调用专门续训的分类器。顺序反过来时使用 Scale1169。 | [分类训练](skill_sft/train_stock.py) · [分类器选择](skill_sft/policy.py) |
| 证据检查与定级 | 检查分类器选项和引用。前两项作答未通过校验且调用预算允许时，重新比较五项。合法结束后按选中标准条目给出等级，证据不足时可弃权。 | [候选回退](skill_sft/policy.py) · [终止检查](episode.py) · [运行时组装](native_assets.py) |
| Planner GRPO 对照 | 对同一个训练字段采样多条执行过程，按最终对错、检索排名和引用计算奖励，再更新 Planner。可与 Teacher200 SFT Planner 比较。 | [训练队列](teacher200/rl/campaign.py) · [奖励函数](teacher200/rl/skill_reward.py) · [实验结果](teacher200/README.md) |
| 评估与复算 | 将逐字段预测与参考答案配对，合法结束且类别、等级均正确才计一分。复核脚本汇总每类、每张表的得失，并校验两套续训权重。 | [推理入口](run.py) · [Val 输入](val422/README.md) · [TEST 输入重建](skill_sft/prepare_test.py) · [成绩复算](skill_sft/verify.py) |

复核已有成绩只需 Python 标准库。重新运行推理需要 Qwen3.5-9B 基座和 GPU，重建 TEST 输入还需官方金融测试文件。重新训练两个 Skill 需要 Scale1169 的预处理训练数据。各项依赖与对应命令见[运行说明](skill_sft/README.md)。

独立的 [nontraining 入口](../finance_program_v1/nontraining/README.md) 和 [Val422 数据说明](val422/README.md) 可用于复核既有实验。
