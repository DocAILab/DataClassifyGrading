"""按目标字段的私有标识查询规范元数据，供 Skill 按领域、数据库和表范围读取。"""

from collections.abc import Mapping
from copy import deepcopy
import json
import math
from pathlib import Path

# 源行可能还携带类别和分级答案；这里只索引允许取用的元数据属性。
FIELDS = (
    "field_name",
    "database_name",
    "database_description",
    "table_name",
    "table_description",
    "field_description",
    "field_type",
    "value",
)
# 批量查询保留数据源的真实属性；单项补查只支持库名、表名、类型和值。
REQUESTABLE_FIELDS = tuple(
    key for key in FIELDS if key != "field_name" and not key.endswith("_description")
)
_MISSING = {"", "none", "null", "n/a", "nan"}
_NEIGHBOR_FIELDS = {"field_name", "field_description", "field_type", "value"}
_FIELD_LIMIT = 30


def present(value):
    """识别空值、缺失占位符与浮点 NaN，保留零值。"""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().casefold() not in _MISSING
    if isinstance(value, float) and math.isnan(value):
        return False
    return bool(value) or value == 0


class PoolMetadata:
    """按源记录标识索引允许读取的属性，对外查询限定在目标记录所在领域、库与表。"""

    def __init__(self, rows):
        """检查源标识的唯一性及记录身份，只复制允许读取且有值的元数据字段。"""
        if not isinstance(rows, list):
            raise ValueError("canonical source must be a list")
        self._rows = {}
        # 用公开字段名构建同域、同库的表结构索引，规划时只返回可检索范围。
        self._schemas = {}
        # 分开记录文件声明的列和至少有一行有效值的列，规划不透露目标行的私有数据。
        columns = set()
        populated = set()
        for row in rows:
            source_id = row.get("id") if isinstance(row, Mapping) else None
            if (
                not isinstance(source_id, str)
                or not source_id
                or source_id in self._rows
            ):
                raise ValueError("canonical rows require unique nonempty private IDs")
            raw = row.get("metadata")
            if (
                not isinstance(raw, Mapping)
                or not present(row.get("domain"))
                or not present(raw.get("field_name"))
            ):
                raise ValueError("canonical row requires real domain and field_name")
            columns.update(raw)
            fields = {
                key: deepcopy(raw[key]) for key in FIELDS if present(raw.get(key))
            }
            populated.update(fields)
            self._rows[source_id] = {"domain": row["domain"], "fields": fields}
            if "database_name" in fields and "table_name" in fields:
                scope = (row["domain"], fields["database_name"])
                tables = self._schemas.setdefault(scope, {})
                tables.setdefault(fields["table_name"], set()).add(fields["field_name"])
        self.source_fields = tuple(key for key in FIELDS if key in columns)
        self.requestable_fields = tuple(
            key for key in REQUESTABLE_FIELDS if key in populated
        )

    @classmethod
    def from_canonical(cls, path):
        """从 UTF-8 JSON 文件读取规范记录，并建立元数据索引。"""
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _entry(self, record):
        """按源标识定位记录，再核对领域与字段名。"""
        entry = self._rows.get(record.source_id)
        if entry is None:
            raise ValueError("source id is absent from canonical metadata lookup")
        if (
            entry["domain"] != record.domain
            or entry["fields"]["field_name"] != record.field_name
        ):
            raise ValueError("private lookup does not match domain and field_name")
        return entry

    def get(self, record):
        """返回目标记录允许读取的属性副本。"""
        return deepcopy(self._entry(record)["fields"])

    def context_availability(self, record):
        """只提示是否存在同表其他字段和库内具名表，不提前公布任何名称。"""
        own = self._entry(record)["fields"]
        tables = self._schemas.get((record.domain, own.get("database_name")), {})
        names = tables.get(own.get("table_name"), ())
        return {"same_table_fields": len(names) > 1, "database_tables": bool(tables)}

    def database_rows(self, record, *, same_table=False):
        """按记录身份迭代同领域、同库的属性副本；可将范围进一步限定为目标表。"""
        own = self._entry(record)["fields"]
        database, table = own.get("database_name"), own.get("table_name")
        if not present(database) or (same_table and not present(table)):
            return
        for entry in self._rows.values():
            fields = entry["fields"]
            if (
                entry["domain"] != record.domain
                or fields.get("database_name") != database
            ):
                continue
            if not same_table or fields.get("table_name") == table:
                yield deepcopy(fields)

    def _same_table(self, record):
        """在同表记录中按字段名与内容稳定排序，为重名字段确定固定的首条记录。"""
        return sorted(
            self.database_rows(record, same_table=True),
            key=lambda row: (
                str(row["field_name"]),
                json.dumps(row, sort_keys=True, ensure_ascii=False),
            ),
        )

    def table_fields(self, record):
        """排除目标字段并按邻居字段名去重，返回最多 30 个字段及覆盖统计。"""
        own = self.get(record)
        # 同名邻居可能来自多条源记录；稳定排序后保留第一条。
        unique = {}
        for row in self._same_table(record):
            if row["field_name"] != record.field_name:
                unique.setdefault(row["field_name"], row)
        neighbors = list(unique.values())
        visible = [
            {k: deepcopy(v) for k, v in row.items() if k in _NEIGHBOR_FIELDS}
            for row in neighbors[:_FIELD_LIMIT]
        ]
        return {
            "database_name": own.get("database_name"),
            "table_name": own.get("table_name"),
            "fields": visible,
            "available_count": len(neighbors),
            "returned_count": len(visible),
            "truncated": len(neighbors) > _FIELD_LIMIT,
            "omitted_count": max(0, len(neighbors) - _FIELD_LIMIT),
            "coverage": "canonical-val-same-table-only",
            "missing_locators": [
                k for k in ("database_name", "table_name") if k not in own
            ],
        }

    def expand(self, record, names):
        """核对选中名字均来自可见的同表候选，按请求顺序取回字段详情。"""
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "selected context must be a nonempty distinct list of actual field names"
            )
        actual = {row["field_name"]: row for row in self.table_fields(record)["fields"]}
        if any(name not in actual for name in names):
            raise ValueError(
                "context field is outside actual bounded same-table candidates"
            )
        return [deepcopy(actual[name]) for name in names]
