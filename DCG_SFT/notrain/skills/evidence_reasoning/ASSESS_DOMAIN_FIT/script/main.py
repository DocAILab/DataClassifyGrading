"""评估字段名与给定领域的语义关联。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """选类前，判断字段名中的领域专有词和通用技术词。"""
    return run_model(context, inputs, contract)
