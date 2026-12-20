"""从已选类别的标准条目读取敏感等级。"""

from src.skill_runtime.core import Observation, SkillExecutionError, skill


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """核对输入与当前状态及冻结标准一致后，返回该条目规定的等级。"""
    category = inputs["aligned_category"]
    entry = inputs["aligned_standard_entry"]
    # 同时核对当前选择和目录中的正式条目，防止沿用其他候选的等级。
    if (
        category != context.state.get("category")
        or entry != context.state.get("aligned_standard_entry")
        or entry != context.category_catalog.frozen_entry(category)
    ):
        raise SkillExecutionError(
            "grade must consume actual selected canonical standard entry"
        )
    level = entry["grading_level"]
    return Observation(
        contract.name,
        "success",
        f"Frozen standard {category} assigns {level}",
        {"grading_level": level},
        metadata={"controller_bound_grade": True},
    )
