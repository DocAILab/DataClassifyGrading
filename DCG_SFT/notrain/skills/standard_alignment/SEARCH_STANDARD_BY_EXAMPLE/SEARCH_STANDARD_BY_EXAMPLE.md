---
name: SEARCH_STANDARD_BY_EXAMPLE
dsl: standard_alignment
required_inputs: [field_name, domain, semantic_query, standard_candidates]
optional_inputs: []
produces: [standard_example_hits]
terminal: false
---
# SEARCH_STANDARD_BY_EXAMPLE

核对目标字段属性与候选的实例。quote 必须完整照抄该项 examples 中的一项。没有直接相关的实例时返回空列表。严禁编造或借用相邻字段举例。
仅使用实际可见的输入，不得重写候选、确定最终类别或推断等级。
