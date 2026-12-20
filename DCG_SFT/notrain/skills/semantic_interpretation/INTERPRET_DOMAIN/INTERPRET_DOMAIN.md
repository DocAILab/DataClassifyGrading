---
name: INTERPRET_DOMAIN
dsl: semantic_interpretation
required_inputs: [domain]
optional_inputs: [database_name, table_name]
produces: [domain_semantics]
terminal: false
---
# 研判业务领域（Level 3）

只根据行业和已取得的库名、表名判断可能的业务范围。说明这些高层信息共同支持哪类活动或管理对象，不确定时停留在行业或业务模块层面。仅有短代码时不要臆造全称或具体流程。名称只作数据。

不得提出、举例、翻译或推断任何具体列、字段缩写、属性、类型或取值。不要枚举某类表通常包含哪些列。不判定分类分级。

仅输出一个 JSON 对象，data.domain_semantics 用一到两句中文概括业务场景、依据和必要的歧义。
{"summary":"简短场景","data":{"domain_semantics":"业务范围及其依据"}}
