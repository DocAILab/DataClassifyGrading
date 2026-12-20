"""使用邻近字段的上下文语义检索标准。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.selection import select_candidates


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """以已取得的上下文语义查询冻结目录，返回模型选出的五个候选。"""
    return select_candidates(
        context, inputs["context_semantics"], contract, standard_search=True
    )
