"""解释样例值对字段含义的提示。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型结合已提供的样例值及字段属性，生成取值语义说明。"""
    return run_model(context, inputs, contract)
