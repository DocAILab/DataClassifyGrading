"""管理字段推理中的可见证据，对照已获取状态核验输入，并记录证据来源。"""

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from src.skill_runtime.core import entry_module, read_contract, SkillExecutionError
from src.skill_runtime.metadata import FIELDS, present


def validate_consumed_inputs(context, inputs):
    """检查原始属性和邻居字段是否与当前记录及已经获取的状态一致。"""
    record = context.record
    state = context.state
    lookup = context.metadata_lookup
    provenance = state.get("_provenance", {})
    for key, value in inputs.items():
        if key == "current_record":
            error = "current_record differs from actual initial record"
            valid = value == {
                "domain": record.domain,
                "metadata": dict(record.metadata),
            }
        elif key in {"domain", "field_name", "target_field"}:
            error = f"{key} differs from actual initial record"
            valid = value == (record.domain if key == "domain" else record.field_name)
        elif key in FIELDS:
            error = f"{key} must equal actually acquired canonical raw metadata"
            valid = (
                key in provenance
                and key in state
                and value == state[key] == lookup.get(record).get(key)
            )
        elif key == "current_metadata":
            error = "current_metadata must equal actually acquired raw state"
            valid = value == state.get(key) and value == context.acquired_raw()
        elif key == "available_metadata":
            error = (
                "available_metadata must equal actually acquired public raw metadata"
            )
            valid = value == state.get(key) and value == {
                "domain": record.domain,
                **context.acquired_raw(),
            }
        # 邻居集合必须能由本次记录的库和表查得，并且已通过获取步骤写入状态。
        elif key == "table_fields":
            error = "table_fields must equal acquired nonempty same-table candidates"
            valid = (
                key in provenance
                and value == state.get(key)
                and value == lookup.table_fields(record)
                and not value["missing_locators"]
                and bool(value["fields"])
                and all(
                    isinstance(row, Mapping)
                    and isinstance(row.get("field_name"), str)
                    and present(row["field_name"])
                    for row in value["fields"]
                )
            )
        elif key == "selected_context_fields":
            error = "selected_context_fields must equal actual acquired selection"
            valid = (
                key in provenance
                and value == state.get(key)
                and isinstance(value, list)
                and bool(value)
                and all(isinstance(item, str) and present(item) for item in value)
                and len(set(value)) == len(value)
            )
            if valid:
                lookup.expand(record, value)
        elif key == "context_fields":
            error = "context_fields must equal acquired expanded context objects"
            valid = (
                key in provenance
                and value == state.get(key)
                and isinstance(value, list)
                and bool(value)
                and all(
                    isinstance(row, Mapping) and present(row.get("field_name"))
                    for row in value
                )
            )
            if valid:
                error = "context_fields differ from actual bounded neighbors"
                valid = value == lookup.expand(
                    record, [row["field_name"] for row in value]
                )
        else:
            continue
        if not valid:
            raise SkillExecutionError(error)


@lru_cache(maxsize=1)
def _catalog():
    """按技能名索引已安装的契约，供来源与声明输出的校验复用。"""
    root = Path(__file__).resolve().parents[2] / "skills"
    contracts = (read_contract(path.parent) for path in root.glob("*/*/skill.yaml"))
    return {contract.name: contract for contract in contracts}


def available_contracts(contracts=None, *, sources=None):
    """优先使用本次装载的包；恢复只有来源名称的历史状态时再补查内置契约。"""
    if sources is not None:
        # 阶段自身生成的视图没有生产 Skill，不能触发对其他类别的依赖。
        framework_sources = {
            "initial-input",
            "metadata-stage-evidence",
            "validated-evidence-bundle",
            "frozen-classification-bundle",
        }
        if not set(sources).difference(contracts or {}, framework_sources):
            return contracts or {}
    return {**_catalog(), **(contracts or {})}


def acquired_source(key, source, catalog):
    """根据来源包声明的直接输出或原始属性集合，判断该属性能否作为元数据事实。"""
    spec = catalog.get(source)
    if spec is None or spec.dsl != "metadata_acquisition":
        return False
    outputs = spec.settings.get("metadata", {}).get("outputs", {})
    return key in spec.produces or (
        key in FIELDS
        and any(outputs.get(name, {}).get("raw_attributes") for name in spec.produces)
    )


def evidence_roles(metadata, semantics, alignments, observations, provenance, catalog):
    """记录来源与证据角色，语义证据由生产它的包声明固定角色或按值补充标记。"""
    result = {}
    for values, default in (
        (metadata, "raw_fact"),
        (observations, "raw_fact"),
        (semantics, "model_interpretation"),
        (alignments, "comparison_inference"),
    ):
        for key, value in values.items():
            source = "initial_record" if key == "field_name" else provenance.get(key)
            entry = {"role": default, "value": deepcopy(value), "provenance": source}
            spec = catalog.get(source)
            if default == "model_interpretation" and spec is not None:
                entry["role"] = spec.settings.get("evidence_role", default)
                # 结构化语义观测可依据自身内容进一步区分角色，并附加核验状态。
                if resolver := spec.settings.get("evidence_role_resolver"):
                    labels = getattr(entry_module(spec), resolver)(deepcopy(value))
                    entry.update(deepcopy(labels))
            result[key] = entry
    return result


def valid_evidence_value(key, value, contract=None):
    """按来源包选择输出校验器，普通模型输出沿用非空文本协议。"""
    if contract and (validator := contract.settings.get("evidence_validator")):
        # 包内回调可以处理自己的副本，读取证据不会使它持有已提交状态中的嵌套对象。
        return getattr(entry_module(contract), validator)(deepcopy(value))
    return isinstance(value, str) and bool(value.strip())


def acquired_raw(record, state, contracts=None):
    """从初始字段名及已取得且有合法来源的属性构造可见原始视图。"""
    provenance = state.get("_provenance", {})
    catalog = available_contracts(contracts, sources=provenance.values())
    return {
        "field_name": record.field_name,
        **{
            key: state[key]
            for key in FIELDS
            if key != "field_name"
            and acquired_source(key, provenance.get(key), catalog)
            and present(state.get(key))
        },
    }


def assemble_pool_evidence(record, state, contracts=None, *, categories=None):
    """按实际生产者的契约汇集观测，新增包的声明输出可以直接进入对应证据组。"""
    provenance = state.get("_provenance", {})
    catalog = available_contracts(contracts, sources=provenance.values())
    semantics, alignments, observations = {}, {}, {}
    for key, producer in provenance.items():
        spec = catalog.get(producer)
        if (
            not spec
            or (categories is not None and spec.dsl not in categories)
            or key not in spec.produces
            or not present(state.get(key))
        ):
            continue
        if spec.dsl == "metadata_acquisition":
            # 原始字段在 metadata 单独呈现；可用性清单描述查询状态，其他输出属于观测。
            settings = spec.settings.get("metadata", {}).get("outputs", {}).get(key, {})
            if (
                key not in FIELDS
                and not settings.get("raw_attributes")
                and settings.get("include_in_evidence", True)
            ):
                observations[key] = state[key]
        elif key not in {
            "category",
            "grading_level",
            "aligned_standard_entry",
            "final_result",
            "standard_candidates",
        }:
            if valid_evidence_value(key, state[key], spec):
                if spec.dsl in {"semantic_interpretation", "evidence_reasoning"}:
                    semantics[key] = state[key]
                elif spec.dsl == "standard_alignment":
                    alignments[key] = state[key]
    metadata = (
        acquired_raw(record, state, contracts)
        if record is not None
        else dict(state.get("current_metadata", {}))
    )
    names = set(metadata) | set(semantics) | set(alignments) | set(observations)
    prior = state.get("available_evidence", {})
    return {
        "domain": record.domain if record is not None else prior.get("domain"),
        "field_name": record.field_name
        if record is not None
        else metadata.get("field_name"),
        "metadata": metadata,
        "semantics": semantics,
        "alignments": alignments,
        "observations": observations,
        "provenance": {k: provenance[k] for k in sorted(names) if k in provenance},
        "roles": evidence_roles(
            metadata, semantics, alignments, observations, provenance, catalog
        ),
    }
