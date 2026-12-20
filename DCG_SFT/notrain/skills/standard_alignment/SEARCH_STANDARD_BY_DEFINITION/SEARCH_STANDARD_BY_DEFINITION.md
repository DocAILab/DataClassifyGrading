---
name: SEARCH_STANDARD_BY_DEFINITION
dsl: standard_alignment
required_inputs: [field_name, domain, semantic_query, standard_candidates]
optional_inputs: []
produces: [standard_definition_hits]
terminal: false
---
# SEARCH_STANDARD_BY_DEFINITION

以目标字段为中心，逐项核对候选定义的适用对象、属性和限制。quote 必须逐字引用该项 definition 的实质性片段。reason 解释满足、冲突或缺少何种证据。无适用定义可核实时返回空列表。
仅使用实际可见的输入，不得重写候选、确定最终类别或推断等级。
