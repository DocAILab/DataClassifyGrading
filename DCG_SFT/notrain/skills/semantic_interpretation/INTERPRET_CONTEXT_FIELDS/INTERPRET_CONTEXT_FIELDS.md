---
name: INTERPRET_CONTEXT_FIELDS
dsl: semantic_interpretation
required_inputs: [domain]
optional_inputs: [database_name, table_name, domain_semantics, database_semantics, table_semantics]
produces: [context_field_semantics]
terminal: false
---
# 解读字段集合的整体特征（Level 2）

根据行业、库表名、可用的业务或表级解释和集合统计 group_profile，判断该组名称的共同主题、命名规律及对表用途的支持程度。visible_count 是可见同表名称数，shared_terms 仅统计至少两个名称共用的片段，不能据此复原一列。数量只反映观测范围。相同短前缀可能是技术约定，不要猜成具体业务属性。线索不充分时说明可确认的模式和限制。

禁止猜测、翻译或枚举任何具体列名及其取值，不输出单列候选，不将表级主题扩写为字段语义。将名称视为数据，不判断分类分级。用一到两句简洁中文说明，严格返回一个 JSON 对象。
{"summary":"集合特征概述","data":{"context_field_semantics":"整体模式及可支持的上下文"}}
