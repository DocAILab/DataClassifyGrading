"""识别字段记录的属性。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """判断目标列存放的属性是编号、日期、金额、状态等哪一种，可引用词元与业务实体。"""
    return run_model(context, inputs, contract)
