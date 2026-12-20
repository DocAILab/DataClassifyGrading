"""主检索后，比较容易混淆的候选。已有实例或定义证据时优先引用它们。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.standard_review import inspect_candidates


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """选取至少两个易混候选，结合已提交的实例和定义证据，在各自 reason 中说明共同条件、最小区别及尚待核实的事实。quote 必须照抄该项 definition 的实质性原文。无法区分则标为未知。"""
    return inspect_candidates(context, inputs, contract, mode="boundary")
