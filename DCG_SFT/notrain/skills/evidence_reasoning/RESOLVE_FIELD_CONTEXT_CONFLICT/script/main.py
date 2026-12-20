"""判断字段名与命名语境是否冲突。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """选类前，检查目标字段与库表、同表字段命名是否冲突。"""
    return run_model(context, inputs, contract)
