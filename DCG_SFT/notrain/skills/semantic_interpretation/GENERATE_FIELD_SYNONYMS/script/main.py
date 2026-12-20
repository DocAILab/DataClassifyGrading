"""生成可供检索的同义表达。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """依据领域与字段名，结合可选词元和字段语义，列出同一含义的少量可检索别称。"""
    return run_model(context, inputs, contract)
