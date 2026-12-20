"""识别并分析元数据之间的矛盾。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """选类前，检查已获元数据与语义推断是否矛盾。"""
    return run_model(context, inputs, contract)
