"""获取全部叶子类别，逐类评估目标字段的支持证据。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.reasoning_review import run_standard_review


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """怀疑漏召时，选类前评估全部叶子类别的证据支持度。"""
    return run_standard_review(context, inputs, contract, full_catalog=True)
