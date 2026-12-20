"""读取已展开上下文字段的字段类型。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.metadata import read_context_attribute


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """从实际上下文字段提取已有类型，并报告缺少类型的情况。"""
    return read_context_attribute(context, inputs, contract, "field_type")
