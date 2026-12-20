"""综合字段的语义线索。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """综合已有的字段解释及可选语义，说明记录对象、实际属性和不确定性。"""
    return run_model(context, inputs, contract)
