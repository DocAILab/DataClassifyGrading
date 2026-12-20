"""两个选择阶段共用的消息协议，包内可覆写候选数量、输出指令及重试反馈。"""

from dataclasses import dataclass
import json

# 两轮使用各自的回复格式和纠错提示，短编号由冻结目录统一分配。
TOP_K_RULE = (
    'Return exactly one JSON object: {"option_ids":["C001",...],'
    '"summary":"reason"}. The list MUST contain exactly {top_k} distinct '
    "option IDs from category_options, ranked best first. If fewer than {top_k} "
    "are strong matches, include weaker but plausible supplied options to fill every slot. "
    "Copy the short option_id exactly. Do not output long category paths, canonical "
    "category IDs, duplicates, invented option IDs, or a different top-N. "
    "Limit summary to one short phrase (at most 20 characters); do not put "
    "quotation marks, line breaks, or a long explanation inside summary. "
    "Close the summary string and the JSON object."
)
TOP_ONE_RULE = (
    'Return exactly one JSON object: {"option_id":"one supplied short option ID",'
    '"summary":"reason"}. Do not choose outside candidate_details. '
    "Limit summary to one short phrase (at most 20 characters); do not put "
    "quotation marks, line breaks, or a long explanation inside summary. "
    "Close the summary string and the JSON object."
)
TOP_K_RETRY = (
    "Your Top-K response failed validation: {error}. "
    "Return a complete new JSON object with exactly {top_k} "
    "distinct option IDs copied from category_options. "
    "Use option_ids and summary only; never use canonical paths or IDs. "
    "Keep summary to one short phrase and close the JSON object."
)
TOP_ONE_RETRY = (
    "Your Top-1 response failed validation: {error}. "
    "Return one complete JSON object with option_id copied from "
    "candidate_details and a brief summary. Close the object with "
    "a closing brace }. Keep summary to one short phrase. "
    "Do not use any option outside candidate_details."
)


@dataclass(frozen=True)
class SelectionSettings:
    """记录本 Skill 的候选数、最大尝试次数和本次应发送的指令。"""

    top_k: int
    max_attempts: int
    output_rule: str
    retry_message: str

    @classmethod
    def from_contract(cls, contract, output_rule, retry_message):
        """读取当前包的设置，用候选数填充模板，并保留普通 JSON 花括号。"""
        settings = contract.settings
        top_k = settings.get("top_k", 5)
        max_attempts = settings.get("max_attempts", 2)
        if type(top_k) is not int or top_k < 1:
            raise ValueError(f"{contract.name}: top_k must be a positive integer")
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError(
                f"{contract.name}: max_attempts must be a positive integer"
            )
        output_rule = settings.get("output_rule", output_rule)
        retry_message = settings.get("retry_message", retry_message)
        if not isinstance(output_rule, str) or not output_rule.strip():
            raise ValueError(f"{contract.name}: output_rule must be nonempty text")
        if not isinstance(retry_message, str) or not retry_message.strip():
            raise ValueError(f"{contract.name}: retry_message must be nonempty text")
        return cls(
            top_k,
            max_attempts,
            output_rule.replace("{top_k}", str(top_k)),
            retry_message.replace("{top_k}", str(top_k)),
        )


def _selection_messages(contract, payload, output_rule):
    """将候选选择规则与输入打包，保留两种选择阶段共用的消息格式。"""
    return [
        {
            "role": "system",
            "content": f"Execute only the selected Skill {contract.name}.\n{contract.body}\n{output_rule}",
        },
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]


def shortlist_messages(
    contract, record, semantic_query, category_options, evidence, settings
):
    """按当前包设置的候选数量，把字段、查询与目录选项组成召回消息。"""
    prompt_input = {
        "record_input": {
            "domain": record.domain,
            "field_name": record.field_name,
        },
        "semantic_query": semantic_query,
        "top_k": settings.top_k,
        "category_options": category_options,
        "available_evidence": evidence,
    }

    return _selection_messages(contract, prompt_input, settings.output_rule)


def category_messages(contract, all_evidence, details, available_evidence, settings):
    """把前一阶段候选的标准详情与可见证据组成最终单选消息。"""
    prompt_input = {
        "all_available_evidence": all_evidence,
        "candidate_details": details,
        "available_evidence": available_evidence,
    }
    return _selection_messages(contract, prompt_input, settings.output_rule)


def retry_selection_messages(messages, raw, error, retry_template):
    """保留原始回答和解析失败原因，让模型按本阶段的格式重新作答。"""
    return [
        *messages,
        {"role": "assistant", "content": raw if isinstance(raw, str) else ""},
        {"role": "user", "content": retry_template.replace("{error}", str(error))},
    ]
