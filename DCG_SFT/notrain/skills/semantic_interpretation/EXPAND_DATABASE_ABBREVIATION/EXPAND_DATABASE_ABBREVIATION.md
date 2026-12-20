---
name: EXPAND_DATABASE_ABBREVIATION
dsl: semantic_interpretation
required_inputs: [database_name]
optional_inputs: [domain, domain_semantics]
produces: [database_abbreviation_semantics]
terminal: false
---
# 展开数据库名缩写

从库名中识别系统或业务模块的简称，区分环境和版本标记。比较英文缩写与拼音首字母的常见展开，结合业务领域和已知表名，选出最能解释这些线索的中文库名。

例如，`HIS_DB` 若用于医院且出现挂号、门诊等表名，HIS 很可能是 Hospital Information System，可译为“医院信息系统库”。DB 表示数据库。

只有库名时也要给出有依据的推测。若缩写可能是内部代号，说明最可能的用途以及无法确认的部分。不要照抄简称或编造正式系统名称。

仅按以下格式返回 JSON，不判断分类或级别。
{"summary":"简短结论","data":{"database_abbreviation_semantics":{"translation":"中文译名","explanation":"说明简称可能指什么系统、判断依据和业务范围"}}}
