"""使用当前语义查询检索分类标准。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.selection import select_candidates


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型根据语义查询对冻结目录排序，并返回五个实际候选。"""
    return select_candidates(
        context, inputs["semantic_query"], contract, standard_search=True
    )
