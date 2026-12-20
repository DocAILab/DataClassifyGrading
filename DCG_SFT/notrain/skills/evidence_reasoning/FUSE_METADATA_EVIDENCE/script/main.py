"""整合不同层级的元数据证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型合并已提交的元数据线索，生成综合证据说明。"""
    return run_model(context, inputs, contract)
