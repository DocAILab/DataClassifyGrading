"""寻找与候选类别定义或适用条件明确冲突的字段证据。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.reasoning_review import run_standard_review


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """两个候选易混淆时，选类前逐项检验是否有直接反证。"""
    return run_standard_review(context, inputs, contract)
