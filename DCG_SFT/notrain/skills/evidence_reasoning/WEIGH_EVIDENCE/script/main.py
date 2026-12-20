"""评估各项证据在当前判断中的相对分量。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """让模型对提交的证据集给出相对重要性及依据。"""
    return run_model(context, inputs, contract)
