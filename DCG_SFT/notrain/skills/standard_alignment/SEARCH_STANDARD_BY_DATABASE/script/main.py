"""使用数据库语义检索分类标准。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.selection import select_candidates


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """以数据库语义查询冻结目录，返回模型选出的五个候选。"""
    return select_candidates(
        context, inputs["database_semantics"], contract, standard_search=True
    )
