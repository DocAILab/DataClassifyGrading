"""在选类前逐项核验候选是否满足标准条件。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.reasoning_review import run_standard_review


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """选类前逐项核验召回候选与标准适用条件。"""
    return run_standard_review(context, inputs, contract)
