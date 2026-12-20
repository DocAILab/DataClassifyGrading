"""汇总数据库层面的已有证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型整理数据库证据，提取可用于解释目标字段的线索。"""
    return run_model(context, inputs, contract)
