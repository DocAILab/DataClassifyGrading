"""汇总相邻字段提供的上下文证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型综合上下文字段的已有证据，生成面向目标字段的证据摘要。"""
    return run_model(context, inputs, contract)
