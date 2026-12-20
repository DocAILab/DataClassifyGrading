"""判断当前证据能否支持分类分级。"""

from collections.abc import Mapping

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


def valid_shape(value) -> bool:
    """核对充分性判断的两个字段：是否充分须是布尔值，并附有非空理由。"""
    return (
        isinstance(value, Mapping)
        and set(value) == {"sufficient", "rationale"}
        and type(value["sufficient"]) is bool
        and isinstance(value["rationale"], str)
        and bool(value["rationale"].strip())
    )


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """返回充分性判断及其理由，并校验布尔值和理由的格式。"""
    return run_model(context, inputs, contract)
