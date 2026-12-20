"""按真实目录逐条核验推理辅助证据，将通过检查的模型结论转成全局状态支持的文本。"""

from dataclasses import replace
import json

from src.skill_runtime.core import SkillExecutionError
from src.skill_runtime.model import generate_observation
from src.state.alignment import candidates


class QuoteMismatch(SkillExecutionError):
    """反证缺少可核验原文，允许包内有限次要求重新取证。"""


def _review_scope(context, inputs, full_catalog):
    """限定可见范围，依据已校验的候选或完整目录取标准原文，不展示等级。"""
    prior = candidates(context)
    if not prior or inputs.get("standard_candidates", prior) != prior:
        raise SkillExecutionError("辅助核验必须使用本字段已召回的候选")
    if inputs["all_available_evidence"] != context.assemble_evidence():
        raise SkillExecutionError("辅助核验必须使用本字段已提交的证据")
    catalog = context.category_catalog
    selected = {row["category"] for row in prior}
    rows = catalog.labels() if full_catalog else prior
    ids = [row["category"] for row in rows]
    return [
        {**detail, "in_shortlist": key in selected}
        for key, detail in zip(ids, catalog.option_details(ids))
    ]


def _review_messages(contract, inputs, details):
    """逐项提供必答编号和判定选项，要求明确冲突可追溯到原始证据。"""
    key, = contract.produces
    statuses = contract.settings["statuses"]
    rules = (
        f"Execute only the selected Skill {contract.name}.\n{contract.body}\n"
        "只返回一个 JSON 对象，严格按 output_schema 的编号逐项填写。"
        "每项 status 只能选一个给定状态，reason 用一句简短中文说明具体依据。"
        "若判为明确冲突，必须在该项另加 standard_quote 和 field_quote，分别逐字摘录"
        "该项 description 中的条件与 metadata 中目标字段的原始名称、类型或样例片段。"
        "任一无法引用时应标证据不足。其他状态无需摘录。"
    )
    schema = {
        row["option_id"]: {"status": " / ".join(statuses), "reason": "简短依据"}
        for row in details
    }
    payload = {
        "skill": contract.name,
        "resolved_inputs": {**inputs, "standard_details": details},
        "output_schema": {"summary": "非空概述", "data": {key: schema}},
    }
    return [
        {"role": "system", "content": rules},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _has_quote(quote, values):
    """检查模型摘录的非空文本是否确实出现在相应原文里。"""
    return isinstance(quote, str) and bool(quote.strip()) and any(
        quote in str(value) for value in values if value is not None
    )


def _review_text(rows, details, statuses, metadata):
    """拒绝遗漏、额外编号、非法状态或无依据反证，并按原目录顺序输出。"""
    if not isinstance(rows, dict) or set(rows) != {d["option_id"] for d in details}:
        raise SkillExecutionError("逐项核验结果必须完整覆盖给定编号")
    facts = [metadata.get(key) for key in ("field_name", "field_type", "value")]
    lines = []
    for detail in details:
        code = detail["option_id"]
        row = rows[code]
        if not isinstance(row, dict) or row.get("status") not in statuses:
            raise SkillExecutionError(f"{code} 的核验状态无效")
        reason = row.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise SkillExecutionError(f"{code} 缺少核验依据")
        status = row["status"]
        # 明确反证需要同时引用标准及字段事实。仅缺少元数据不能当作反证。
        if status == "明确冲突":
            standard, field = row.get("standard_quote"), row.get("field_quote")
            if not _has_quote(standard, [detail["description"]]):
                raise QuoteMismatch(f"{code} 的 standard_quote 未出现在该编号的 description 中")
            if not _has_quote(field, facts):
                raise QuoteMismatch(f"{code} 的 field_quote 未出现在目标字段原始属性中")
            reason = f"{reason.strip()}（标准「{standard}」，字段「{field}」）"
        scope = "" if detail["in_shortlist"] else "（候选外，仅供诊断）"
        lines.append(f"{code} {detail['label']}{scope}：{status}，{reason.strip()}")
    return "\n".join(lines)


def run_standard_review(context, inputs, contract, *, full_catalog=False):
    """生成并校验逐类判断，只发布声明的辅助证据，不更改候选或分类。"""
    details = _review_scope(context, inputs, full_catalog)
    messages = _review_messages(contract, inputs, details)
    key, = contract.produces
    metadata = inputs["all_available_evidence"]["metadata"]

    result = {}

    def validate(observation):
        """在框架的生成错误处理范围内核验模型回复，以便失败时保留调用记录。"""
        result[key] = _review_text(
            observation.data[key], details, contract.settings["statuses"], metadata
        )

    # 首次核验失败时不发布任何中间产物。传输异常、漏项或状态错误仍直接向上报告。
    budget = contract.settings.get("max_quote_corrections", 0)
    if type(budget) is not int or budget not in (0, 1):
        raise SkillExecutionError("max_quote_corrections 必须为 0 或 1")
    for attempt in range(budget + 1):
        try:
            observation = generate_observation(context, contract, messages, validate=validate)
        except QuoteMismatch as exc:
            if attempt >= budget:
                raise
            # 只提示具体的引用位置错误，不把无效反证重新作为字段证据输入。
            messages = [dict(m) for m in messages]
            messages[0]["content"] += (
                f"\n上一份输出未通过核验，{exc}。请重新核对所有编号并给出完整 JSON。"
                "标记明确冲突必须能逐字复制两处相反的原文，无法核实时标为证据不足。"
            )
            continue
        metadata = {**observation.metadata, "review_retries": attempt, "model_call_count": attempt + 1}
        return replace(observation, data=result, metadata=metadata)
