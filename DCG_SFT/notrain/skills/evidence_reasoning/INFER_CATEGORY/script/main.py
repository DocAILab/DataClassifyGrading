"""通过统一的候选选择逻辑确定字段类别。"""

from dataclasses import replace

from src.skill_runtime.core import Observation, skill
from skills._shared.selection import select_category


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """从先前候选中选定类别并绑定标准条目，在观测中记录本次请求的技能名。"""
    observation = select_category(context, inputs, contract)
    return replace(
        observation, metadata={**observation.metadata, "requested_skill": contract.name}
    )
