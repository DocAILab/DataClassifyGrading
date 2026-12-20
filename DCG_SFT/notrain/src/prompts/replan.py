"""为未通过预检的计划提供反馈，要求模型重新选择一份完整的合法计划。"""

import json


def correction_messages(messages, previous, error):
    """从已经公开的工具和输入计算可执行首步，提示模型更换缺少依赖的步骤。"""
    payload = json.loads(messages[-1]["content"])
    available = set(payload["available_inputs"])
    ready = [
        tool["name"]
        for tool in payload["skill_library"]
        if available.issuperset(tool["required_inputs"])
    ]
    return [
        *messages,
        {"role": "assistant", "content": previous},
        {
            "role": "user",
            "content": (
                f"Plan rejected before execution. Validation error: {error}. "
                f"Tools ready now: {ready}. Choose a different plan. "
                "If a tool is missing a required input, omit that tool or insert a producer "
                "of that exact input before it. Prefer one ready tool when it meets the goal. "
                "Return a corrected JSON program only. Choose the shortest valid plan that "
                "achieves this stage's goal. Omit all automatically bound arguments, using "
                "an empty object {}. Do not use unavailable inputs or literal evidence."
            ),
        },
    ]
