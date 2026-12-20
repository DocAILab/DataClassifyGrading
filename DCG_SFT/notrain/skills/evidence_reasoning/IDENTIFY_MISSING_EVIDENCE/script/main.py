"""识别区分候选类别仍缺少的证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """结合候选类别检查现有证据，让模型指出待补充的信息。"""
    return run_model(context, inputs, contract)
