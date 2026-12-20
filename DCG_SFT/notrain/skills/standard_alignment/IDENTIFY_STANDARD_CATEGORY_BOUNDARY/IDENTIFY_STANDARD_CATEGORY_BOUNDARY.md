---
name: IDENTIFY_STANDARD_CATEGORY_BOUNDARY
dsl: standard_alignment
required_inputs: [field_name, domain, semantic_query, standard_candidates]
optional_inputs: [standard_example_hits, standard_definition_hits]
produces: [standard_category_boundary]
terminal: false
---
# IDENTIFY_STANDARD_CATEGORY_BOUNDARY

选取至少两个易混候选，结合已提交的实例和定义证据，在各自 reason 中说明共同条件、最小区别及尚待核实的事实。quote 必须照抄该项 definition 的实质性原文。无法区分则标为未知。
仅使用实际可见的输入，不得重写候选、确定最终类别或推断等级。
