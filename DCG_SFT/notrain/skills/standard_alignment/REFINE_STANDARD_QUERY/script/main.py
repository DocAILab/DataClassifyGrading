"""依据前次检索结果调整标准检索条件。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型结合已有结果和当前语义状态，返回细化后的查询。"""
    return run_model(context, inputs, contract)
