---
name: INTERPRET_TABLE_NAME
dsl: semantic_interpretation
required_inputs: [table_name]
optional_inputs: [domain, table_abbreviation_semantics, database_semantics, context_field_semantics, domain_semantics, database_abbreviation_semantics]
produces: [table_semantics]
terminal: false
---
# 翻译数据表名

拆解表名中的英文单词、缩写和拼音首字母，区分技术前缀与业务词。结合所属数据库和业务领域，推测表的主题及一行代表的对象或事件。只解释表级含义，保留不确定性。

例如，`order_item` 可译为“订单明细表”。item 提示一行可能对应订单中的一个商品项。

即使只有表名，也要给出最有依据的中文表名。若只能推测主题，说明哪些细节尚不确定。不要照抄原名或臆造表结构。

仅按以下格式返回 JSON，不判断分类或级别。
{"summary":"简短结论","data":{"table_semantics":{"translation":"中文译名","explanation":"说明名称和业务背景如何提示表的主题和每行的含义"}}}
