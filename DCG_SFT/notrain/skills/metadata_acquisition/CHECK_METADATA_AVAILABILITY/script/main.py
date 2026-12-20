"""列出当前阶段可见与尚缺的元数据。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.metadata import observed, scoped_fields


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """检查当前字段的作用域，按已取得的属性生成可用和缺失两份清单。"""
    scoped_fields(context, inputs)
    # 可见范围由已取得的元数据决定，底层数据源可能还保存着其他属性。
    visible = {"domain": context.record.domain, **context.acquired_raw()}
    return observed(
        contract,
        {
            "metadata_availability": {
                "available": list(visible),
                "missing": [
                    key
                    for key in context.metadata_lookup.requestable_fields
                    if key not in visible
                ],
            }
        },
    )
