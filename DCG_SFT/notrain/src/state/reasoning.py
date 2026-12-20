"""为证据推理绑定公开观测，并按标准目录核验最终的字段类别与敏感等级。"""

from collections.abc import Mapping

from src.skill_runtime.core import SkillExecutionError
from src.skill_runtime.metadata import present

from .alignment import candidates
from .evidence import valid_evidence_value
from .metadata import canonical_reference


# 模型选类后，后续 Skill 可按各自契约使用同一个已核验类别的不同名称。
SELECTION = {"category", "aligned_standard_entry"}
DECISION = SELECTION | {"grading_level", "final_result"}
CATEGORY_ALIASES = ("aligned_category", "candidate_category", "category_candidate")


def exposed_inputs(context, *, decisions=False):
    """按实际来源组装可选证据；新计划只能基于上游候选重新选类和分级。"""
    prior = candidates(context)
    if not prior:
        raise SkillExecutionError("Stage 4 需要 Stage 3 已检索并核验的标准候选")
    evidence = context.assemble_evidence()
    semantics = evidence["semantics"]
    alignments = evidence["alignments"]
    values = {
        **evidence["metadata"],
        **evidence["observations"],
        **semantics,
        **alignments,
        "domain": context.record.domain,
        "standard_candidates": prior,
        "candidate_standard_categories": prior,
        "candidate_categories": prior,
        "available_metadata": context.state["available_metadata"],
        "available_metadata_evidence": semantics,
        "standard_alignment_evidence": alignments,
    }
    # 不同证据类 Skill 可消费整个证据包，或仅消费其处理范围内的证据。
    for key in (
        "current_evidence",
        "current_evidence_state",
        "all_available_evidence",
        "available_evidence",
        "evidence",
        "evidence_set",
    ):
        values[key] = evidence
    for key, prefixes in {
        "available_field_evidence": ("field_", "disambiguated_", "value_"),
        "context_field_evidence": ("context_",),
        "available_table_evidence": ("table_",),
        "available_database_evidence": ("database_",),
    }.items():
        values[key] = {
            name: value
            for name, value in semantics.items()
            if name.startswith(prefixes)
        }
    if len(alignments) >= 2:
        values["conflicting_standard_alignments"] = alignments
    if decisions and SELECTION <= context.state.keys():
        category = context.state["category"]
        values.update(dict.fromkeys(CATEGORY_ALIASES, category))
        values.update({key: context.state[key] for key in SELECTION})
        if "grading_level" in context.state and "final_evidence_state" in context.state:
            level = context.state["grading_level"]
            values["grading_level_candidate"] = level
            values["grading_level"] = level
            values["final_evidence_state"] = context.state["final_evidence_state"]
    return {key: value for key, value in values.items() if present(value)}


def resolve_inputs(contract, arguments, context, state):
    """仅从本字段已提交的证据解析必需参数和显式请求的可选参数。"""
    required = set(contract.required_inputs)
    if (
        contract.dsl != "evidence_reasoning"
        or state is not context.state
        or not isinstance(arguments, Mapping)
        or not arguments.keys() <= required.union(contract.optional_inputs)
    ):
        raise SkillExecutionError("无效的证据推理输入")
    values = exposed_inputs(context, decisions=True)
    result = {}
    for key in (*contract.required_inputs, *contract.optional_inputs):
        if key not in required and key not in arguments:
            continue
        if key not in values:
            raise SkillExecutionError(f"缺少本字段已核验的证据：{key}")
        if key in arguments and arguments[key] != canonical_reference(key):
            raise SkillExecutionError(f"{key} 只能通过规范引用绑定")
        result[key] = values[key]
    return result


def publish_reasoning(context, draft, observation, contract):
    """在共享状态的提交事务内检查、冻结推理结果，任一不匹配即回滚本次观测。"""
    outputs = set(observation.data)
    for key in outputs - DECISION:
        if not valid_evidence_value(key, draft[key], contract):
            raise SkillExecutionError(f"{key} 未满足推理证据契约")
    if not outputs & DECISION:
        return
    # 重新选类后即使类别相同，也须重新验证本轮等级，避免沿用上次结果。
    provenance = draft["_provenance"]
    if outputs & SELECTION:
        if not SELECTION <= outputs:
            raise SkillExecutionError("分类必须同时提供类别和绑定的标准条目")
        for key in {"grading_level", "final_evidence_state", "final_result"} - outputs:
            draft.pop(key, None)
            provenance.pop(key, None)
    category = draft.get("category")
    prior = candidates(context)
    if (
        not isinstance(category, str)
        or not prior
        or category not in {item["category"] for item in prior}
    ):
        raise SkillExecutionError("所选类别不在本字段的标准候选中")
    entry = context.category_catalog.frozen_entry(category)
    if draft.get("aligned_standard_entry") != entry:
        raise SkillExecutionError("所选类别与冻结目录条目不一致")
    if not outputs & {"grading_level", "final_result"}:
        return
    level = draft.get("grading_level")
    if (
        not isinstance(level, str)
        or not level.strip()
        or level != entry.get("grading_level")
    ):
        raise SkillExecutionError("字段等级与所选类别的标准等级不一致")
    result = {"category": category, "grading_level": level}
    if "final_result" in outputs and draft["final_result"] != result:
        raise SkillExecutionError("最终判定与已核验的分类分级不一致")
    # 两步计划可以直接发布判定，带终审的计划还会由终审包再次检查冻结快照。
    if "grading_level" in outputs:
        draft["final_evidence_state"] = {
            **result,
            "aligned_standard_entry": entry,
            "standard_candidates": prior,
        }
        provenance["final_evidence_state"] = "frozen-classification-bundle"
        if "final_result" not in outputs:
            draft["final_result"] = result
            provenance["final_result"] = "frozen-classification-bundle"
