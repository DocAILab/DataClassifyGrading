"""主检索后，核对候选定义中的适用对象、属性和限制条件，区分支持、冲突和未知。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.standard_review import inspect_candidates


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """以目标字段为中心，逐项核对候选定义的适用对象、属性和限制。quote 必须逐字引用该项 definition 的实质性片段。reason 解释满足、冲突或缺少何种证据。无适用定义可核实时返回空列表。"""
    return inspect_candidates(context, inputs, contract, mode="definition")
