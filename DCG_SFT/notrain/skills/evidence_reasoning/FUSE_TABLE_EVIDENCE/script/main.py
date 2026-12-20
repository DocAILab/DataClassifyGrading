"""汇总字段所在数据表的证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型整合已有表级线索，生成关于目标字段所在表的证据说明。"""
    return run_model(context, inputs, contract)
