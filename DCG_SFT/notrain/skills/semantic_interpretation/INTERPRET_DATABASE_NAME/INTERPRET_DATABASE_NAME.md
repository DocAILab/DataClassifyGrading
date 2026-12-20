---
name: INTERPRET_DATABASE_NAME
dsl: semantic_interpretation
required_inputs: [database_name]
optional_inputs: [domain, database_abbreviation_semantics, domain_semantics]
produces: [database_semantics]
terminal: false
---
# 翻译数据库名

区分英文业务词、拼音首字母和表示环境、版本或存储层次的标记。结合已知领域和表名，推测这个库服务于哪项业务，可能集中管理哪类数据。

例如，`billing_prod` 中 billing 指计费，prod 通常指生产环境，可译为“计费生产库”。仅凭库名无法确定是否包含支付流水。

只有库名时也要根据现有线索给出最可信的中文库名。遇到歧义，说明推测依据和不确定之处。不要复述原名或用单张表概括全库。

仅按以下格式返回 JSON，不判断分类或级别。
{"summary":"简短结论","data":{"database_semantics":{"translation":"中文译名","explanation":"解释库名中的线索及其提示的业务范围"}}}
