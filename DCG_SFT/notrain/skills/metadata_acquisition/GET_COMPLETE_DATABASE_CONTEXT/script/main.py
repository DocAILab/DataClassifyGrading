"""读取目标数据库在当前数据源中的表和字段上下文。"""

from src.skill_runtime.core import Observation, SkillExecutionError, skill
from src.skill_runtime.metadata import present
from skills._shared.metadata import observed, scoped_fields


def _database_context(own, database_rows, limits):
    """按表汇总字段和说明，按包中配置的上限截断，并保留完整的覆盖统计。"""
    database = own.get("database_name")
    table_limit = limits["tables"]
    field_limit = limits["fields_per_table"]
    if any(type(limit) is not int or limit < 0 for limit in (table_limit, field_limit)):
        raise SkillExecutionError(
            "database context limits must be nonnegative integers"
        )
    coverage = "canonical-val-available-tables-only"
    if not present(database):
        return {
            "tables": [],
            "coverage": coverage,
            "missing_locators": ["database_name"],
            "truncated": False,
            "omitted_count": 0,
            "available_count": 0,
        }
    # 缺表名的源行单独计数，避免被归入一个假想的表。
    tables = {}
    omitted_rows = 0
    for fields in database_rows:
        name = fields.get("table_name")
        if not present(name):
            omitted_rows += 1
            continue
        table = tables.setdefault(name, {"field_names": set()})
        table["field_names"].add(fields["field_name"])
        if "table_description" in fields:
            table.setdefault("descriptions", set()).add(fields["table_description"])
    ordered = []
    # 先排序再截断，以便在同一输入上复现可见的表和字段集合。
    for name in sorted(tables):
        table = tables[name]
        field_names = sorted(table["field_names"])
        summary = {
            "table_name": name,
            "field_names": field_names[:field_limit],
            "available_field_count": len(field_names),
            "omitted_field_count": max(0, len(field_names) - field_limit),
        }
        # 只随汇总附带源记录已有的说明，未提供的列不生成空占位。
        if "descriptions" in table:
            summary["table_descriptions"] = sorted(table["descriptions"])
        ordered.append(summary)
    result = {
        "database_name": database,
        "tables": ordered[:table_limit],
        "available_count": len(ordered),
        "returned_count": min(table_limit, len(ordered)),
        "truncated": len(ordered) > table_limit,
        "omitted_count": max(0, len(ordered) - table_limit),
        "omitted_unlocated_rows": omitted_rows,
        "coverage": coverage,
        "missing_locators": [],
    }
    if "database_description" in own:
        result["database_description"] = own["database_description"]
    return result


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """读取已定位数据库内的行，并用本包约定的表数和字段数形成数据库观测。"""
    own = scoped_fields(context, inputs)
    rows = context.metadata_lookup.database_rows(context.record)
    data = _database_context(own, rows, contract.settings["context_limits"])
    return observed(contract, {"database_context": data})
