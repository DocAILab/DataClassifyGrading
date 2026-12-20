"""归纳候选条目与标准对齐后留下的证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型汇总已有对齐结果，说明标准所支持的判断及其依据。"""
    return run_model(context, inputs, contract)
