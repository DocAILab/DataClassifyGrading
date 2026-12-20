"""使用细化后的语义查询再次检索标准。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.selection import select_candidates


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型按更新的查询对冻结目录排序，返回五个实际候选条目。"""
    return select_candidates(
        context, inputs["refined_semantic_query"], contract, standard_search=True
    )
