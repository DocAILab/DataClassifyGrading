"""主检索后按原始字段名和词元查全目录的字面命中，标注位置及是否入选。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.standard_lookup import word_search


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """按真实字面查找，无命中时给出明确记录，避免将名称相似直接等同于类别。"""
    return word_search(context, inputs, contract, fuzzy=False)
