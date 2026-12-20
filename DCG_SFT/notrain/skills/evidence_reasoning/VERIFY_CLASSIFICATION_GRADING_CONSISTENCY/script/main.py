"""审视候选类别与候选敏感等级的一致性。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型结合当前证据评估类别与等级是否相符，返回核验意见。"""
    return run_model(context, inputs, contract)
