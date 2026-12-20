---
name: FUZZY_STANDARD_SEARCH
dsl: standard_alignment
required_inputs: [field_name, standard_candidates]
optional_inputs: []
produces: [standard_fuzzy_hits]
terminal: false
---
# FUZZY_STANDARD_SEARCH

只报告可核验的重合与差异。近似和短词只作弱线索。
仅使用实际可见的输入，不得重写候选、确定最终类别或推断等级。
