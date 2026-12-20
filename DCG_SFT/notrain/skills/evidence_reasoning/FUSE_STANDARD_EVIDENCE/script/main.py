"""汇总多项标准对齐产生的证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型综合标准对齐结果，形成后续类别判断可用的依据。"""
    return run_model(context, inputs, contract)
