"""生成框架通用的模型调用消息，执行正文和输出键来自各 Skill 自己的契约。"""

import json


def observation_messages(contract, inputs):
    """把所选 Skill 的提示正文、已解析参数和输出键组成生成请求。"""
    system = (
        f"Execute only the selected Skill {contract.name}.\n"
        f"DSL: {contract.dsl}\n"
        f"Contract:\n{contract.body}\n"
        "Use only the resolved inputs. Return exactly one JSON object with summary and data."
    )
    payload = {
        "skill": contract.name,
        "resolved_inputs": dict(inputs),
        "output_schema": {
            "summary": "non-empty natural-language observation",
            "data": {
                name: "required output"
                if contract.settings.get("evidence_validator")
                else "one nonempty text string, never an object or list"
                for name in contract.produces
            },
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]
