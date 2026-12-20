"""评估字段名称在给定领域内是否存在多种合理解释。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """选类前，名称有多种合理释义时对照歧义来源。"""
    return run_model(context, inputs, contract)
