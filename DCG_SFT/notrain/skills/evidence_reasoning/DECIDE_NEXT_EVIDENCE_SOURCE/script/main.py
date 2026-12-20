"""判断下一步值得查阅哪种证据。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """结合当前证据状态和可用元数据，给出后续取证建议。"""
    return run_model(context, inputs, contract)
