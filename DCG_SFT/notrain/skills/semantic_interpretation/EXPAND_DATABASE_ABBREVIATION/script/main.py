"""展开库名中的英文缩写或拼音首字母，推测所属系统和业务范围。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.name_translation import run_translation, valid_shape as valid_shape


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """按名称翻译协议返回中文译名和推测依据。"""
    return run_translation(context, inputs, contract)
