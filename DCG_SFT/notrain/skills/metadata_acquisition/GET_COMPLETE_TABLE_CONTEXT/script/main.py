"""读取目标字段及其同表邻近字段的上下文。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.metadata import observed, scoped_fields


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """提取目标字段与同表字段，并返回元数据缺失及覆盖情况。"""
    own = scoped_fields(context, inputs)
    data = {
        "target": own,
        **context.metadata_lookup.table_fields(context.record),
        "missing_target_attributes": [
            key for key in context.metadata_lookup.requestable_fields if key not in own
        ],
    }
    return observed(contract, {"table_context": data})
