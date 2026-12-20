"""主检索后需要排查遗漏时，枚举当前领域全部叶类、数量与可核验来源。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.standard_lookup import inventory


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """只读冻结标准目录。清单独立于正式候选，不作截断或重新排序。"""
    return inventory(context, inputs, contract)
