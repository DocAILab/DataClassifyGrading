"""区分字段的多种含义。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """结合字段解释及可用的领域、实体、属性和同义表达，比较容易混淆的含义。"""
    return run_model(context, inputs, contract)
