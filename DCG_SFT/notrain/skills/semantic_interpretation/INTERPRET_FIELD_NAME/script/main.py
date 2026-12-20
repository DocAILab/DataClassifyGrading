"""将字段名译成中文，推测它记录的业务属性。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.name_translation import run_translation, valid_shape as valid_shape


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """按名称翻译协议返回中文译名和推测依据。"""
    return run_translation(context, inputs, contract)
