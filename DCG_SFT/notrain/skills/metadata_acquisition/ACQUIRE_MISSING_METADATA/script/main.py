"""按当前记录身份读取字段元数据。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.metadata import observed, scoped_fields


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """校验目标字段的作用域，返回源记录中已提供的允许属性。"""
    own = scoped_fields(context, inputs)
    return observed(contract, {"field_metadata": own})
