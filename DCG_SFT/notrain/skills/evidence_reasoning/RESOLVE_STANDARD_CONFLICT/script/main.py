"""分析不同标准对齐结果之间的冲突。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型核对相互矛盾的标准对齐证据，提出有依据的处理意见。"""
    return run_model(context, inputs, contract)
