"""解释数据类型。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """依据已获取的类型和可选字段名说明存储形式及其对字段含义的约束。"""
    return run_model(context, inputs, contract)
