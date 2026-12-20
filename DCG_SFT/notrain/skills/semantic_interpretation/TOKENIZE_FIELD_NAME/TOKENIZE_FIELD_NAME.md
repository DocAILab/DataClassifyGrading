---
name: TOKENIZE_FIELD_NAME
dsl: semantic_interpretation
required_inputs: [field_name]
optional_inputs: []
produces: [field_tokens]
terminal: false
---
# 拆分字段名称

使用确定性规则，按分隔符、数字边界、小写到大写的变化及大写缩略词后接普通单词的边界拆分。用空格分隔原始片段，保留无法识别的缩写。仅返回词元，不翻译、不推断业务。
