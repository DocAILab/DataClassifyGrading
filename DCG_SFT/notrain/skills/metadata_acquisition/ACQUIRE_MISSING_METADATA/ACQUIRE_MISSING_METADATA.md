---
name: ACQUIRE_MISSING_METADATA
dsl: metadata_acquisition
required_inputs: [current_record]
optional_inputs: []
produces: [field_metadata]
terminal: false
---
# 获取当前字段元数据

在当前记录对应的范围内一次读取允许公开且实际存在的属性，作为 field_metadata 发布。保留 0 和 false 等真实值。仅记录一次查询，不要求指定待补字段，也不猜测缺失内容。
