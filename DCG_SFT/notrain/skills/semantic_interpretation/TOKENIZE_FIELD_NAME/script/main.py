"""按名称的拼写边界生成有序词元，不调用模型。"""

import re

from src.skill_runtime.core import Observation, SkillExecutionError, skill


# 先识别独立数字和分隔符，再拆分 lowerCamel 与 IDCard 这类缩写衔接。
_BOUNDARY = re.compile(
    r"[\W_]+|(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)"
    r"|(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """按原顺序返回名称片段，仅含符号的名称保留原样以免丢失输入。"""
    source = inputs["field_name"]
    if not isinstance(source, str) or not source.strip():
        raise SkillExecutionError("字段名必须为非空文本")
    tokens = " ".join(filter(None, _BOUNDARY.split(source))) or source.strip()
    return Observation(
        contract.name, "success", f"字段词元为 {tokens}", {"field_tokens": tokens}
    )
