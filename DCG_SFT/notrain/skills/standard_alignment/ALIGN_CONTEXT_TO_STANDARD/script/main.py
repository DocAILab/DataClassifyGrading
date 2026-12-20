"""将邻近字段的语义与已召回的标准条目对齐。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.alignment import run_alignment


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """核对候选来源，补入对应条目描述，让模型比较上下文语义与标准。"""
    return run_alignment(context, inputs, contract)
