"""主检索后，按字段语义核对候选标准实际列举的实例。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.standard_review import inspect_candidates


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """核对目标字段属性与候选的实例。quote 必须完整照抄该项 examples 中的一项。没有直接相关的实例时返回空列表。严禁编造或借用相邻字段举例。"""
    return inspect_candidates(context, inputs, contract, mode="example")
