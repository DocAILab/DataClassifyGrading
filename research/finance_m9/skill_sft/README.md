# 金融分类 Skill SFT

Teacher200 学生 Planner 配合两套从 Scale1169 独立续训的 LoRA。排序器给 12 个标准类别排序，分类器先检查前两项。若首项为股票（C004）、次项为机构交易（C011），由专门训练的分类器作答。其他候选组合由 Scale1169 作答。前两项的选择或原文引用未通过校验且预算允许时，流程回到完整的五项候选。

## 入选方案的成绩

一个字段必须合法结束，并同时答对类别和敏感等级才计一分。两列使用相同的 Planner、排序权重和查表上下文。基线由 Scale1169 完成分类，入选方案按上述候选顺序调用股票与机构交易分类器。

| 评估 | 排序 SFT 基线 | 入选方案 | 改对 / 改错 |
| --- | ---: | ---: | ---: |
| 完整 Val422 | 247/422（58.5%） | **260/422（61.6%）** | 13 / 0 |
| Val 股票 | 8/30 | 21/30 | 13 / 0 |
| Val 机构交易 | 85/90 | 85/90 | 0 / 0 |
| Val 债券 | 81/100 | 81/100 | 0 / 0 |
| 官方 TEST 的 16 张具名表 | 281/417（67.4%） | **284/417（68.1%）** | 3 / 0 |
| TEST 股票 | 21/34 | 24/34 | 3 / 0 |
| TEST 机构交易 | 121/121 | 121/121 | 0 / 0 |
| TEST 债券 | 38/117 | 38/117 | 0 / 0 |

Val 两版均有 419 次合法终止，调用次数为 3052→3051。TEST 两版均有 417 次合法终止、2985 次调用。TEST 的三处增益分布在两张股票表，另 14 张表持平。417 个字段来自官方 427 个测试字段中的全部具名表。评估分两批运行（107、310），每张表的完整上下文均放在同一批。这些表与 Scale1169 训练表、Val 具名表无交集，曾用于此前的项目评估。

股票规则在验证集上选定。13 个改对的验证字段来自两张表，回答均只引用表说明。17 个股票验证错题原本已将真类排第一。更早的 Teacher200 SFT Planner 配合基座检索在 Val 上为 198/422；排序续训和缩小首轮候选后为 247/422，此次末端分类改动进一步提升到 260/422。[逐字段预测](results/fields.csv) · [Val 逐表与逐类成绩](results/val-scores.json) · [TEST 逐表与逐类成绩](results/test-scores.json) · [引用核对](results/citation-audit.json)

历史成绩按每个字段的完整原生运行重建。基线路径从未触发新调用时，采用基线运行。需要专家时，核对专家运行中每次调用的候选顺序符合冻结规则后采用整条记录。另在 GPU 直接运行 7 个验证字段，预测、终止原因及调用次数全部与重建结果一致。[7 个字段的核验记录](results/live-replay-verification.json)

## 权重与训练

| 角色 | 训练字段 | 训练呈现 | 更新步数 | 文件 |
| --- | ---: | ---: | ---: | --- |
| 类别排序 | 44 | 66 | 11 | [排序 LoRA 与训练清单](weights/ranker/) |
| 股票与机构交易分类 | 32 | 64 | 16 | [分类 LoRA 与训练清单](weights/stock_trade/) |

两套适配器分别从同一份 [Scale1169](../teacher200/weights/skill/) 开始。排序训练包含债券与机构交易的双顺序样本及其他类别的训练样本。末端分类训练使用 16 对股票与交易字段，两种顺序各训练一次，并监督原文引用。股票侧 16 个训练字段来自一张表。每份权重附有训练收据、样本 ID 和权重 SHA-256。[排序训练代码](train_ranker.py) · [末端分类训练代码](train_stock.py)

## 复核与运行

以下命令从 `research/finance_m9` 目录运行。第一条只需 Python 标准库，逐字段复算两组成绩、每张表和每类的得失，并校验权重及训练清单的 SHA-256。

```bash
python skill_sft/verify.py
python run.py evaluate --skill-sft --model "$FINANCE_BASE_MODEL" \
  --planner teacher200/weights/sft --skill teacher200/weights/skill \
  --data val422/val422-inputs.json --references val422/val422-references.json \
  --output runs/skill-sft-val --seed 20261202
```

复跑 TEST 时从官方金融数据集的 `DCG_FIN_TEST.json` 重建两个输入批次。脚本按实验记录中的 ID、顺序及可见元数据选择字段，模型只接收公开输入。

```bash
python skill_sft/prepare_test.py /path/to/DCG_FIN_TEST.json runs/skill-sft-test-inputs
for n in 107 310; do
  python run.py evaluate --skill-sft --split TEST --model "$FINANCE_BASE_MODEL" \
    --planner teacher200/weights/sft --skill teacher200/weights/skill \
    --data "runs/skill-sft-test-inputs/test${n}.json" \
    --output "runs/skill-sft-test-${n}" --seed 20261202
done
```

重新训练需要原 Scale1169 的预处理目录（含 `encoded-train.json` 和 `cohort-inputs.json`），分别运行以下命令。GPU 环境和基座权重使用已有的 [Teacher200 配置](../teacher200/README.md)。

```bash
mkdir -p runs
python skill_sft/train_ranker.py "$SCALE1169_DATA" "$FINANCE_BASE_MODEL" teacher200/weights/skill runs/ranker-fit val422/val422-inputs.json
python skill_sft/train_stock.py "$SCALE1169_DATA" "$FINANCE_BASE_MODEL" teacher200/weights/skill runs/stock-fit
```
