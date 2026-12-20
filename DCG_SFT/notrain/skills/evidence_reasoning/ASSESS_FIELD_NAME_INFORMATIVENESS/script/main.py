"""评估字段名对业务对象、属性和限定条件的表达是否充分。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """选类前，判断名称能否明确业务对象、记录属性和限定条件。"""
    return run_model(context, inputs, contract)
