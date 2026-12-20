"""从已提交观测构造 Stage 2 的公开证据，并在每一步执行前绑定真实输入。"""

from collections.abc import Mapping
from copy import deepcopy

from src.skill_runtime.core import SkillExecutionError
from src.skill_runtime.metadata import FIELDS

from .evidence import assemble_pool_evidence
from .metadata import canonical_reference
from .store import InferenceState


_SOURCES = {"metadata_acquisition", "semantic_interpretation"}
# 即使扩展包声明了同名产物，也不能覆盖内部对象、评分答案或后续阶段的保留结果。
_RESERVED = {
    "id",
    "source_id",
    "metadata_lookup",
    "category_catalog",
    "answers_by_id",
    "gold",
    "label",
    "labels",
    "ground_truth",
    "classification",
    "grading",
    "category",
    "grading_level",
    "standard_candidates",
    "aligned_standard_entry",
    "final_result",
    "final_evidence_state",
    "current_record",
    "target_field",
    "availability_ledger",
    "available_evidence",
    "all_available_evidence",
    "current_metadata",
    "available_metadata",
    "missing_metadata_type",
    "missing_metadata_types",
    "semantic_query",
}
# 原始属性和观测有自己的获取契约，语义包即便输出同名文本也不能充当这些输入。
_METADATA_NAMES = {
    "domain",
    *FIELDS,
    "field_metadata",
    "acquired_metadata",
    "metadata_availability",
    "table_fields",
    "selected_context_fields",
    "context_fields",
    "context_field_types",
    "context_field_descriptions",
    "context_field_values",
    "table_context",
    "database_context",
}


def _public_key(key):
    """先核验生产者，再排除明确保留的状态键与私有命名空间。"""
    return (
        isinstance(key, str)
        and not key.startswith(("_", "gold_", "private_"))
        and key not in _RESERVED
    )


def public_output(key):
    """判断语义包声明的输出是否能作为后续调用的语义输入。"""
    return _public_key(key) and key not in _METADATA_NAMES


def visible_evidence(context, state=None):
    """从同一份状态中读取合法来源的元数据与语义，保留包声明的证据角色。"""
    if state is None:
        state = context.state
    if isinstance(state, InferenceState):
        state.require_record(context.record)
        evidence = state.assemble_evidence(context.skill_contracts, categories=_SOURCES)
    else:
        evidence = deepcopy(
            assemble_pool_evidence(
                context.record, state, context.skill_contracts, categories=_SOURCES
            )
        )
    observations = {
        key: value
        for key, value in evidence["observations"].items()
        if key != "domain" and _public_key(key)
    }
    semantics = {
        key: value for key, value in evidence["semantics"].items() if public_output(key)
    }
    # 每项证据的值只发送一次。角色保留原始来源及摘录协议的核验状态。
    keys = evidence["metadata"].keys() | observations.keys() | semantics.keys()
    roles = {
        key: {k: v for k, v in evidence["roles"][key].items() if k != "value"}
        for key in sorted(keys)
    }
    roles["domain"] = {"role": "raw_fact", "provenance": "initial_record"}
    return {
        "domain": context.record.domain,
        "visible_metadata": evidence["metadata"],
        "metadata_observations": observations,
        "semantic_evidence": semantics,
        "evidence_roles": roles,
    }


def exposed_inputs(context, state=None):
    """返回已经可绑定的值；字段说明解释和缩写假设均保留自己的产物名。"""
    return _inputs_from_view(visible_evidence(context, state))


def _inputs_from_view(view):
    """基于同一份公开快照汇集可绑定值，避免绑定前后读取不同状态。"""
    return {
        **view["metadata_observations"],
        **view["semantic_evidence"],
        **view["visible_metadata"],
        "domain": view["domain"],
    }


def resolve_inputs(contract, arguments, context, state):
    """绑定必填和显式引用。包可选择继承它声明的、已经提交的上游语义。"""
    if contract.dsl != "semantic_interpretation":
        raise SkillExecutionError("expected a semantic interpretation Skill")
    required = contract.required_inputs
    allowed = set(required) | set(contract.optional_inputs)
    if not isinstance(arguments, Mapping) or not arguments.keys() <= allowed:
        raise SkillExecutionError("binding contains unknown arguments")
    view = visible_evidence(context, state)
    values = _inputs_from_view(view)
    # 继承仅取本字段已验证的语义。不会自动展开原始元数据、后续阶段或私有状态。
    inherited = (
        view["semantic_evidence"]
        if contract.settings.get("inherit_semantics") is True
        else {}
    )
    resolved = {}
    for key in (*required, *contract.optional_inputs):
        if key not in required and key not in arguments and key not in inherited:
            continue
        if key not in values:
            raise SkillExecutionError(f"binding unavailable for {key}")
        reference = canonical_reference(key)
        if key in arguments and arguments[key] != reference:
            raise SkillExecutionError(f"{key} requires canonical reference {reference}")
        resolved[key] = values[key]
    return resolved
