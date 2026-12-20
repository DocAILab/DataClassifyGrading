---
name: EXPAND_TABLE_ABBREVIATION
dsl: semantic_interpretation
required_inputs: [table_name]
optional_inputs: [domain, database_semantics, context_field_semantics, domain_semantics, database_abbreviation_semantics]
produces: [table_abbreviation_semantics]
terminal: false
---
# 展开数据表名缩写

先辨认表名前后缀，再尝试用英文缩写或拼音首字母还原业务词。结合库名和领域，判断缩写指向哪类对象、事件或记录形式，给出完整的中文表名。

例如，销售系统中的 `T_XSDD_MX` 若有订单号、商品编号和数量字段，XSDD 可能指“销售订单”，MX 可能指“明细”，合起来可译为“销售订单明细表”。

即使只有表名，也要按现有线索选择最可信的一种展开。说明哪些字母仍有歧义，不要只重复表名或把推测当作已核实的全称。

仅按以下格式返回 JSON，不判断分类或级别。
{"summary":"简短结论","data":{"table_abbreviation_semantics":{"translation":"中文译名","explanation":"解释关键缩写的展开依据和表的可能用途"}}}
