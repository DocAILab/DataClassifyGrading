"""在实际召回的候选中比较标准条目，并绑定模型选中的匹配项。"""

import json
from collections.abc import Mapping

from src.skill_runtime.core import (
    Observation,
    SkillExecutionError,
    generation_metadata,
    skill,
)


class ComparisonOutputError(ValueError):
    """表示候选比较结果违反约定的返回格式。"""


def _unique_object(pairs):
    """逐项组装 JSON 对象，遇到重复键时报告比较结果无效。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ComparisonOutputError(f"duplicate comparison key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    """在解析时拒绝 NaN、Infinity 等 JSON 标准以外的常量。"""
    raise ComparisonOutputError(f"non-JSON comparison constant: {value}")


def _reason_limit(contract):
    """读取本包设置的理由长度上限，供生成提示和回复校验共同使用。"""
    limit = contract.settings["max_reason_length"]
    if type(limit) is not int or limit < 1:
        raise ValueError(
            f"{contract.name}: max_reason_length must be a positive integer"
        )
    return limit


def parse_comparison_output(raw, candidate_option_ids, *, max_reason_length=None):
    """校验决策、候选编号和理由，返回匹配或无匹配的决定。"""
    if max_reason_length is None:
        max_reason_length = _reason_limit(run.contract)
    if not isinstance(raw, str) or not raw.strip():
        raise ComparisonOutputError("comparison response must be nonempty JSON text")
    try:
        value = json.loads(
            raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ComparisonOutputError(f"invalid comparison JSON: {exc}") from exc
    if not isinstance(value, Mapping) or set(value) != {
        "decision",
        "option_id",
        "reason",
    }:
        raise ComparisonOutputError(
            "comparison must contain exactly decision, option_id, reason"
        )
    reason = value["reason"]
    if (
        not isinstance(reason, str)
        or not reason.strip()
        or len(reason) > max_reason_length
    ):
        raise ComparisonOutputError(
            f"comparison reason must be nonempty text of at most {max_reason_length} characters"
        )
    # 匹配必须引用本轮的候选短编号，无匹配时编号应为 null。
    decision, option_id = value["decision"], value["option_id"]
    if decision == "match":
        if not isinstance(option_id, str) or option_id not in candidate_option_ids:
            raise ComparisonOutputError(
                "comparison match option_id must be an actual current candidate short ID"
            )
    elif decision == "no_match":
        if option_id is not None:
            raise ComparisonOutputError("comparison no_match option_id must be null")
    else:
        raise ComparisonOutputError("comparison decision must be match or no_match")
    return value


def comparison_messages(contract, resolved, correction_context, max_reason_length):
    """准备候选对齐消息，重试时附上先前失败所产生的纠正信息。"""
    system = (
        f"Execute only the selected Skill {contract.name}.\n"
        f"DSL: {contract.dsl}\nContract:\n{contract.body}\n"
        "Use only the resolved inputs. Return exactly one compact JSON decision with "
        "decision, option_id, reason; no Markdown or extra fields."
    )
    payload = {
        "skill": contract.name,
        "resolved_inputs": resolved,
        "output_schema": {
            "decision": "match or no_match",
            "option_id": "one exact short option_id from standard_candidate_details for match; null for no_match",
            "reason": f"non-empty brief string, at most {max_reason_length} characters",
        },
    }
    # 重新比较时，将上一轮提供的纠正信息放入本次请求。
    if correction_context is not None:
        payload["correction_context"] = correction_context
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def comparison_inputs(context, inputs):
    """核对候选列表与历史状态一致，附上短编号、条目详情及已有证据。"""
    if inputs["standard_candidates"] != context.state.get("standard_candidates"):
        raise SkillExecutionError("alignment must consume actual prior candidates")
    ids = [item["category"] for item in inputs["standard_candidates"]]
    return {
        **inputs,
        "standard_candidate_details": context.category_catalog.option_details(ids),
        "available_evidence": context.assemble_evidence(),
    }


def _aligned_entry(context, option_id):
    """把候选短编号还原为冻结标准条目，并核对它与当前选定类别一致。"""
    catalog = context.category_catalog
    selected = catalog.resolve_option_ids([option_id], 1)[0]
    aligned = catalog.frozen_entry(selected)
    category = aligned.get("category")
    if not isinstance(category, str) or not any(
        isinstance(item, Mapping) and item.get("category") == category
        for item in context.state.get("standard_candidates", [])
    ):
        raise SkillExecutionError(
            "aligned entry must belong to actual retrieved candidates"
        )
    frozen = catalog.frozen_entry(category)
    visible = catalog.details([category])[0]
    if aligned != frozen and aligned != visible:
        raise SkillExecutionError(
            "aligned entry differs from authoritative candidate views"
        )
    # 已有类别选择时，比较结果只能为同一类别补充对齐依据。
    if context.state.get("category") and context.state["category"] != category:
        raise SkillExecutionError(
            "comparison cannot overwrite selected category alignment"
        )
    return frozen


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """提交候选详情与证据，解析模型决定并返回比较理由和对应的冻结条目。"""
    resolved = comparison_inputs(context, inputs)
    max_reason_length = _reason_limit(contract)
    messages = comparison_messages(
        contract, resolved, context.correction_context, max_reason_length
    )
    # 单独记录后端请求失败，保留原提示和生成参数以供复核。
    try:
        raw = context.generate(messages)
    except Exception as exc:
        generation = generation_metadata(context.generate)
        metadata = {
            **getattr(exc, "metadata", {}),
            **generation,
            "messages": messages,
            "raw_response": None,
            "generation": generation,
            "failure_kind": "backend_error",
        }
        raise SkillExecutionError(str(exc), metadata=metadata) from exc
    generation = generation_metadata(context.generate)
    metadata = {
        **generation,
        "messages": messages,
        "raw_response": raw,
        "generation": generation,
    }
    # 达到输出预算而被截断的回答可能不完整，先于 JSON 解析处理。
    if generation.get("truncation_at_budget") is True:
        raise SkillExecutionError(
            "comparison generation reported truncation at output budget",
            metadata={**metadata, "failure_kind": "output_truncated"},
        )
    # 将无匹配、无效输出和其他执行异常区分记录，供调用方决定后续处理。
    try:
        option_ids = [
            item["option_id"] for item in resolved["standard_candidate_details"]
        ]
        decision = parse_comparison_output(
            raw, option_ids, max_reason_length=max_reason_length
        )
        if decision["decision"] == "no_match":
            raise SkillExecutionError(
                decision["reason"], metadata={"failure_kind": "no_match"}
            )
        aligned = _aligned_entry(context, decision["option_id"])
    except (ValueError, SkillExecutionError) as exc:
        failure = getattr(exc, "metadata", {})
        raise SkillExecutionError(
            str(exc),
            metadata={
                **failure,
                **metadata,
                "failure_kind": failure.get("failure_kind", "invalid_output"),
            },
        ) from exc
    except Exception as exc:
        raise SkillExecutionError(
            str(exc), metadata={**metadata, "failure_kind": "unknown_error"}
        ) from exc
    return Observation(
        contract.name,
        "success",
        decision["reason"],
        {"standard_comparison": decision["reason"], "aligned_standard_entry": aligned},
        metadata=metadata,
    )
