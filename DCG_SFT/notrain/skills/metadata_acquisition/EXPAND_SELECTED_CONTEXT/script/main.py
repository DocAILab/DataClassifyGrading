"""根据目标表名及可选的已选名单，读取同库同表的上下文字段。"""

from src.skill_runtime.core import Observation, skill
from skills._shared.metadata import observed, scoped_fields, unavailable


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """核对目标表名，并按可见范围取回真实邻居。"""
    scoped_fields(context, inputs)
    lookup = context.metadata_lookup
    # 显式名单必须通过候选范围校验，空名单或越界名称不能回退到全表。
    if "selected_context_fields" in inputs:
        fields = lookup.expand(context.record, inputs["selected_context_fields"])
    else:
        table = lookup.table_fields(context.record)
        fields = table["fields"]
        if not fields:
            return unavailable(
                contract,
                "当前范围内没有可用的同表邻居",
                missing_locators=table["missing_locators"],
            )
    return observed(contract, {"context_fields": fields})
