---
name: EXPAND_SELECTED_CONTEXT
dsl: metadata_acquisition
required_inputs: [table_name]
optional_inputs: [selected_context_fields]
produces: [context_fields]
terminal: false
---
# 展开同表字段

核对目标表名，只在同领域、同库、同表范围内查找。显式传入已选名单时逐项核验并保留其顺序。未传入时按字段名稳定排序、去重并排除目标自身，最多取 30 项。缺少定位信息或无邻居时报告不可用。
