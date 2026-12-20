"""主检索后按原始字段名核对近似拼写，适用于名称变体和部分重合。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.standard_lookup import word_search


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """只报告可核验的重合与差异。近似和短词只作弱线索。"""
    return word_search(context, inputs, contract, fuzzy=True)
