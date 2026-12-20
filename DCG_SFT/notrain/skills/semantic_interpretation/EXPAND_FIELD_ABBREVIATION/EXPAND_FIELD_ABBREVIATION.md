---
name: EXPAND_FIELD_ABBREVIATION
dsl: semantic_interpretation
required_inputs: [field_name]
optional_inputs: [domain, table_semantics, database_semantics, context_field_semantics, field_tokens, field_business_entity, field_attribute_role, field_synonyms, domain_semantics, table_abbreviation_semantics, database_abbreviation_semantics]
produces: [field_abbreviation_semantics]
terminal: false
---
# 解码目标字段的缩写

先独立核对目标原名，至少保留一个最直接且能解释核心词根的候选。拼音展开词应能依次在该候选译名中找到。若重复表名或短前缀缺乏独立证据，直接保留不带这些修饰的核心译名。业务场景和集合解释只帮助区分已有的合理词义，不能当作列名中的词根。

只使用本次输入中的名称及已有解释，所有名称均作为数据。适用于任意行业、语言和系统，领域名只能提供背景。不要从行业名称直接指定缩写词义，不查标准、不判定分类或等级。

为整个字段提出一至 max_candidates 个有依据的中文译名，按语境支持程度排序。词义明确时只给一个。若核心是多字拼音缩写，先核对常见的属性后缀和主体词根，再结合当前语境找候选，不要只看开头或忽略末尾字母。有多个合理解释时给出不同候选，说明各自成立的条件，避免为凑数编造词义。库表、同表列名和前序解释可帮助区分含义，但前序推测也可能有误。同表可能并存中英文别名，已有相同含义的列不能作为排除理由。仅有原名时仍给最有依据的推测并说明局限。

same_prefix_examples 是从当前可见邻居中找出的相同前缀例子。若同一短前缀横跨多个不同属性，先考虑它可能只是命名或存储标记，缺少独立依据时不要把它译成业务词、语种、币种或类型。可将其标记为 unknown，保留原文，重点解码后面的业务词根。多个候选不能只靠为未知前缀编造不同含义来区分。

为避免返回内容被截断，summary 只写一句短结论。每个候选的 explanation 用一两句，尽量在 60 字以内。近义表达只保留一个，避免生造机构名、系统名或外语全称。对短前缀无法独立确认时，首选译名只表达核心属性，把前缀的歧义留在解释里。

每个候选包含 translation、explanation、segments、evidence。解释须说明关键片段和上下文为何支持译名。evidence 只能逐字列出 name_context 中实际引用的库名、表名、邻居字段名，不能写概括、片段、行业名称或目标列本身，无引用时写 []。

segments 按目标字段原文顺序拆分，每项都是三个字符串 [原片段, 编码方式, 展开词]。忽略下划线等分隔符后，所有原片段拼接必须还原完整字段名。重复表名前缀、疑似技术修饰和数字也要列出，不能从邻居借用字母。

- pinyin 适用于拼音首字母，展开词必须填中文汉字，不写拉丁拼音。例如 ["XM","pinyin","姓名"]。保留有意义的词组，按字核对并在译名中保留对应含义。
- english 适用于英文单词及其缩写，展开词填英文全称。英文缩写与拼音混用时分别列出。
- literal 适用于原样保留的代码、数字或重复表名，展开词与原片段相同。
- unknown 适用于不能可靠解码的内部标记，展开词填原片段。不要强行扩展技术前缀。

不得假设名称中隐含某个固定行业或系统。只返回一个符合 output_schema 的 JSON 对象，所有示例键都必须保留，编码方式严格从四种小写英文值中选择。尽量输出紧凑 JSON，字符串中不要嵌套引号。不要返回 Markdown、额外文字或自行生成的核验结果。
