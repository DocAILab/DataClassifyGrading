"""为元数据阶段绑定已经取得的输入，并将每次查询的观测发布给后续阶段。"""

from collections.abc import Mapping
from copy import deepcopy

from src.skill_runtime.core import SkillExecutionError
from src.skill_runtime.metadata import FIELDS, present

from .evidence import acquired_raw


def metadata_settings(contract):
    """读取包内声明的元数据选项；仅声明 produces 的包使用普通输出发布。"""
    return contract.settings.get("metadata", {})


def possible_outputs(contract, arguments):
    """列出成功执行后可能产生的状态键，供 Planner 在执行前检查步骤依赖。"""
    options = metadata_settings(contract)
    produced = set(contract.produces)
    if any(rule.get("raw_attributes") for rule in options.get("outputs", {}).values()):
        # 单属性查询只解开指定的那一项，普通批量查询可能返回任一允许公开的属性。
        choice = options.get("missing_choice")
        if choice:
            if choice in arguments:
                produced.add(arguments[choice])
        else:
            produced.update(FIELDS)
    return produced


def canonical_reference(key: str) -> str:
    """给静态检查和提示生成提供参数的规范引用文本；执行时另行核验缺失类型的字面值。"""
    if key == "current_record":
        return "$record"
    if key == "domain":
        return "$domain"
    if key in ("field_name", "target_field"):
        return "$metadata.field_name"
    return f"$state.{key}"


def _strict_equal(left, right):
    """逐层检查显式参数的类型和值，避免布尔值与整数等宽松比较通过绑定。"""
    if type(left) is not type(right):
        return False
    if isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _strict_equal(left[k], v) for k, v in right.items()
        )
    if isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _strict_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _raw_view(context, state):
    """对共享状态使用随状态保存的来源契约，对单独传入的草稿按当前上下文计算。"""
    if state is context.state:
        return context.acquired_raw()
    return acquired_raw(context.record, state, context.skill_contracts)


def _binding_value(key, context, state):
    """从公开记录或已发布的状态取得可绑定值，全程无需查询私有元数据。"""
    record = context.record
    if key == "current_record":
        return {"domain": record.domain, "metadata": dict(record.metadata)}
    if key == "domain":
        return record.domain
    if key in ("field_name", "target_field"):
        return record.field_name
    value = state.get(key)
    if key in FIELDS:
        return _raw_view(context, state).get(key)
    if key in ("table_fields", "selected_context_fields", "context_fields"):
        if key not in state["_provenance"]:
            return None
        if key == "table_fields":
            if not isinstance(value, Mapping) or value.get("missing_locators") != []:
                return None
            fields = value.get("fields")
            if (
                value.get("coverage") != "canonical-val-same-table-only"
                or not isinstance(fields, list)
                or not 0 < len(fields) <= 30
                or type(value.get("returned_count")) is not int
                or value["returned_count"] != len(fields)
                or type(value.get("available_count")) is not int
                or value["available_count"] < len(fields)
                or not all(
                    present(value.get(k)) for k in ("database_name", "table_name")
                )
                or not all(
                    isinstance(row, Mapping)
                    and isinstance(row.get("field_name"), str)
                    and present(row["field_name"])
                    for row in fields
                )
            ):
                return None
        elif key == "selected_context_fields":
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(name, str) and present(name) for name in value)
                or len(set(value)) != len(value)
            ):
                return None
        elif (
            not isinstance(value, list)
            or not value
            or not all(
                isinstance(row, Mapping) and present(row.get("field_name"))
                for row in value
            )
        ):
            return None
    return value


def resolve_inputs(contract, arguments, context, state) -> dict:
    """补齐必需参数，按契约核验显式引用或字面值，仅绑定显式传入的可选参数。"""
    if contract.dsl != "metadata_acquisition":
        raise SkillExecutionError("expected a metadata acquisition Skill")
    required = contract.required_inputs
    if not isinstance(arguments, Mapping) or set(arguments) - (
        set(required) | set(contract.optional_inputs)
    ):
        raise SkillExecutionError("binding contains unknown arguments")
    values = {}
    for key in (*required, *contract.optional_inputs):
        supplied = key in arguments
        if not supplied and key not in required:
            continue
        if key == metadata_settings(contract).get("missing_choice"):
            choice = arguments.get(key)
            if (
                not isinstance(choice, str)
                or choice not in context.metadata_lookup.requestable_fields
                or choice not in state.get("missing_metadata_types", ())
                or choice in _raw_view(context, state)
            ):
                raise SkillExecutionError(
                    "missing_metadata_type choice must be an actual missing type"
                )
            values[key] = choice
            continue
        value = _binding_value(key, context, state)
        if not present(value):
            raise SkillExecutionError(f"binding unavailable for {key}")
        reference = canonical_reference(key)
        if supplied:
            original = arguments[key]
            if not (
                type(original) is str and original == reference
            ) and not _strict_equal(original, value):
                raise SkillExecutionError(
                    f"argument {key} differs from canonical binding {reference}"
                )
        values[key] = deepcopy(value)
    return values


def _record_availability(state, scope, target, key, status, observation, value=None):
    """按对象和属性更新一项查询记录，临时错误不会抹去此前已经取得的结果。"""
    entry = {
        "scope": scope,
        "target": deepcopy(target),
        "type": key,
        "status": status,
        "skill": observation.skill,
        "source": observation.metadata.get("source"),
    }
    if status == "obtained":
        entry["value"] = deepcopy(value)
    ledger = state["availability_ledger"]
    for index, old in enumerate(ledger):
        if (old["scope"], old["target"], old["type"]) == (scope, target, key):
            if status != "error" or old["status"] == "error":
                ledger[index] = entry
            return
    ledger.append(entry)


def _publish_neighbor_status(state, observation, fields, key, result):
    """用邻居字段名分别记账，保留同一次查询中部分取得、部分缺失的结果。"""
    available = {
        row["field_name"]: row[key]
        for row in result.get("fields", ())
        if present(row.get(key))
    }
    missing = result.get(
        "missing_fields", observation.metadata.get("missing_fields", ())
    )
    for field in fields:
        name = field["field_name"]
        if name in available:
            _record_availability(
                state,
                "context-field",
                name,
                key,
                "obtained",
                observation,
                available[name],
            )
        elif name in missing or observation.status == "error":
            outcome = "error" if observation.status == "error" else "unavailable"
            _record_availability(
                state, "context-field", name, key, outcome, observation
            )


def _publish_query_status(record, state, observation, inputs, raw, contract):
    """依据输出声明分别记录目标属性、批量查询和邻居属性的可用性。"""
    status = observation.status
    if status != "error" and observation.metadata.get("source") != "canonical-val":
        return
    own = record.field_name
    options = metadata_settings(contract)
    requested = set(contract.produces) & set(FIELDS)
    if choice := options.get("missing_choice"):
        requested.add(inputs[choice])
    for key in sorted(requested):
        if status == "error" or (
            status == "unavailable" and key in observation.metadata.get("missing", ())
        ):
            _record_availability(state, "record", own, key, status, observation)
    for attr, value in sorted(raw.items()):
        _record_availability(state, "record", own, attr, "obtained", observation, value)
    for key, rule in options.get("outputs", {}).items():
        value = observation.data.get(key) if status == "success" else None
        if rule.get("track_query") and status in ("success", "error"):
            target = inputs[rule["target_input"]] if "target_input" in rule else own
            outcome = "obtained" if status == "success" else "error"
            _record_availability(
                state, "query", target, key, outcome, observation, value
            )
        if "neighbor_attribute" in rule:
            _publish_neighbor_status(
                state,
                observation,
                inputs[rule["neighbors_input"]],
                rule["neighbor_attribute"],
                value or {},
            )
        if rule.get("neighbor_records") and status == "success":
            for field in value:
                for attr in FIELDS:
                    if present(field.get(attr)):
                        _record_availability(
                            state,
                            "context-field",
                            field["field_name"],
                            attr,
                            "obtained",
                            observation,
                            field[attr],
                        )


def publish_metadata(record, state, observation, inputs, contract):
    """在本次提交的草稿中展开原始属性、登记可用性，返回是否应更新缺失类型的来源。"""
    options = metadata_settings(contract)
    output_rules = options.get("outputs", {})
    raw = {}
    if observation.status == "success":
        # 普通输出已由状态管理器写入；只把明确声明的属性集合展开为可引用的原始事实。
        for key in contract.produces:
            value = state[key]
            if output_rules.get(key, {}).get("raw_attributes"):
                raw.update(
                    {
                        attr: v
                        for attr, v in value.items()
                        if attr in FIELDS and present(v)
                    }
                )
            elif key in FIELDS and present(value):
                raw[key] = value
        if "field_name" in raw and raw["field_name"] != record.field_name:
            raise SkillExecutionError(
                "observed field_name differs from initial public input"
            )
        state.update(raw)
        state["_provenance"].update(dict.fromkeys(raw, observation.skill))
    _publish_query_status(record, state, observation, inputs, raw, contract)
    return observation.status == "success" and bool(
        raw or options.get("reports_visibility")
    )
