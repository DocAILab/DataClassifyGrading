"""比较多个候选类别各自得到的证据支持。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型逐项对照候选类别与已有证据，给出比较结果。"""
    return run_model(context, inputs, contract)
