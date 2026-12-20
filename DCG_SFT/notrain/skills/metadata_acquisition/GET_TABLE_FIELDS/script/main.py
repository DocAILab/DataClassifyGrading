"""枚举可作为上下文的同表字段。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.metadata import observed, scoped_fields


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """核对目标表，取得受数量上限约束的邻近字段及覆盖统计。"""
    scoped_fields(context, inputs)
    data = context.metadata_lookup.table_fields(context.record)
    return observed(contract, {"table_fields": data})
