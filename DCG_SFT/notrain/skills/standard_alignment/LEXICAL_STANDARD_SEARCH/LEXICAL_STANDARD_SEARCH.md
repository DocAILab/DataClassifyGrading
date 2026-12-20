---
name: LEXICAL_STANDARD_SEARCH
dsl: standard_alignment
required_inputs: [field_name, standard_candidates]
optional_inputs: []
produces: [standard_lexical_hits]
terminal: false
---
# LEXICAL_STANDARD_SEARCH

按真实字面查找，无命中时给出明确记录，避免将名称相似直接等同于类别。
仅使用实际可见的输入，不得重写候选、确定最终类别或推断等级。
