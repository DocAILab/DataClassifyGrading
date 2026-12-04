# 金融字段分类与敏感等级判定

此分支维护金融 M9 主线。Teacher200 学生 Planner 查询字段与表证据，两套从 Scale1169 续训的 Skill 分别用于排序和股票与机构交易分类。完整 Val422 类别和等级同时正确为 **260/422**，官方 TEST 的 16 张具名表为 **284/417**。

| 模块 | 入口 |
| --- | --- |
| 教师采集、200 个训练字段的示范与导出 | [教师数据](research/finance_m9/teacher200/teacher/README.md) |
| Planner SFT 与 GRPO 对照训练、断点与权重 | [Teacher200 实验](research/finance_m9/teacher200/README.md) |
| 分类 Skill SFT、两套 LoRA、端到端推理和逐字段评分 | [入选方案及运行命令](research/finance_m9/skill_sft/README.md) |
| 数据如何流经各模块 | [金融主线说明](research/finance_m9/README.md) |
| 逐个查找代码文件的职责 | [主线代码索引](docs/code-index/README.md) |

在仓库根目录执行以下命令，可用 Python 标准库复核 839 个字段的发布成绩及两套适配器的 SHA-256。

```bash
python research/finance_m9/skill_sft/verify.py
```
