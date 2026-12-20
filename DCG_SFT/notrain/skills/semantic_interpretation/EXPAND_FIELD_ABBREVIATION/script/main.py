"""在字段缩写包内生成多种候选并核对拼写。提交给 state 的仍是原有译名和解释。"""

from dataclasses import replace
import json

from skills._shared.name_translation import name_context, valid_shape as valid_shape
from src.skill_runtime.core import Observation, SkillExecutionError, skill
from src.skill_runtime.model import generate_observation

from .candidates import check_candidates, summarize
from .repair import repair_once


def _same_prefix(names):
    """只根据已观测名称发现重复前缀，提供原始例子，不硬编码前缀与业务含义。"""
    table = names.get("table_name")

    def stem(name):
        """去除与已知表名完全相同的开头，保留实际属性部分。"""
        return name.removeprefix(table + "_") if table else name

    prefix, separator, _ = stem(names["field_name"]).partition("_")
    if not prefix or not separator:
        return []
    matches = [
        name
        for name in names.get("neighbor_names", [])
        if stem(name).casefold().startswith(prefix.casefold() + "_")
    ]
    return matches[:4] if len(matches) >= 2 else []


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """生成并验证候选，按需定向纠错一次，只发布最终的字段语义。"""
    (key,) = contract.produces
    source = inputs["field_name"]
    names = name_context(context)
    limit = contract.settings["max_candidates"]
    budget = contract.settings.get("max_repair_rounds", 0)
    if type(budget) is not int or budget not in (0, 1):
        raise SkillExecutionError("max_repair_rounds 必须为 0 或 1")
    payload = {
        "skill": contract.name,
        "target": "field_name",
        "resolved_inputs": inputs,
        "name_context": names,
        "max_candidates": limit,
        "same_prefix_examples": _same_prefix(names),
        "output_schema": {
            "summary": "简要说明有无歧义",
            "data": {
                key: {
                    "candidates": [
                        {
                            "translation": "整个字段的中文译名",
                            "explanation": "片段依据、所在语境和疑点",
                            "segments": [
                                ["原名片段", "pinyin|english|literal|unknown", "展开词"]
                            ],
                            "evidence": ["实际引用的库名、表名或邻居名，无则用空数组"],
                        }
                    ]
                }
            },
        },
    }

    def generate(request, prompt):
        """首轮和纠错轮使用相同的证据范围、结构和拼写校验，各自记录回复。"""
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
        ]
        candidates = []

        def validate(observation):
            """在模型调用的异常处理范围内核验，保留未通过校验的原始响应。"""
            candidates.extend(check_candidates(observation.data[key], names, limit))

        observed = generate_observation(context, contract, messages, validate)
        return observed, candidates

    observed, checked = generate(payload, contract.body)
    metadata = {**observed.metadata, "model_call_count": 1}
    if budget:
        checked, repair = repair_once(contract, payload, checked, generate)
        if repair is not None:
            metadata.update(model_call_count=2, abbreviation_repair=repair)

    translation, explanation = summarize(checked)
    meaning = {
        "schema": contract.settings["output_protocol"],
        "status": "hypothesis",
        "source_name": source,
        "translation": translation,
        "explanation": explanation,
    }
    # 逐项检查只作调用追踪，防止后续检索将所有弃选词义当作查询词。
    return replace(
        observed,
        summary=f"暂译为“{translation}”。{explanation}",
        data={key: meaning},
        metadata={**metadata, "abbreviation_candidates": checked},
    )
