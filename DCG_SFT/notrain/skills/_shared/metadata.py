"""复用多个元数据 Skill 的目标范围核验、观测构造和属性读取。"""

from collections.abc import Mapping

from src.skill_runtime.core import Observation, SkillExecutionError


def scoped_fields(context, inputs):
    """从源记录取得允许读取的属性，并核验调用者传入的库、表和目标字段。"""
    own = context.metadata_lookup.get(context.record)
    for key in ("table_name", "database_name", "field_name", "target_field"):
        if key in inputs:
            actual = (
                context.record.field_name if key == "target_field" else own.get(key)
            )
            if inputs[key] != actual:
                raise SkillExecutionError(
                    f"{key} differs from actual privately scoped record"
                )
    return own


def observed(contract, data):
    """将成功读取的元数据及其来源包装为观测结果。"""
    summary = f"{contract.purpose} Actual source data loaded with bounded coverage."
    return Observation(
        contract.name, "success", summary, data, metadata={"source": "canonical-val"}
    )


def unavailable(contract, summary, **metadata):
    """返回缺失项与来源，供调用方区分数据缺失和执行错误。"""
    return Observation(
        contract.name,
        "unavailable",
        summary,
        {},
        metadata={**metadata, "source": "canonical-val"},
    )


def read_context_attribute(context, inputs, contract, key):
    """重新查询已选邻居的指定属性，分别报告有值的记录和缺失字段名。"""
    scoped_fields(context, inputs)
    fields = inputs["context_fields"]
    names = fields
    if isinstance(fields, list):
        names = [
            field["field_name"] if isinstance(field, Mapping) else field
            for field in fields
        ]
    expanded = context.metadata_lookup.expand(context.record, names)
    # 同一批邻居可以部分有值，响应保留实际可读项和缺失名单。
    missing = [field["field_name"] for field in expanded if key not in field]
    available = [
        {"field_name": field["field_name"], key: field[key]}
        for field in expanded
        if key in field
    ]
    if not available:
        return unavailable(
            contract, f"No actual context {key} is available", missing_fields=missing
        )
    return observed(
        contract,
        {contract.produces[0]: {"fields": available, "missing_fields": missing}},
    )
