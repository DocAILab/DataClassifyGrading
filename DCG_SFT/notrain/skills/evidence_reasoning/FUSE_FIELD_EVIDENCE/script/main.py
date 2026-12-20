"""汇总目标字段自身的语义证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型整合当前可见的字段证据，生成字段层面的综合说明。"""
    return run_model(context, inputs, contract)
