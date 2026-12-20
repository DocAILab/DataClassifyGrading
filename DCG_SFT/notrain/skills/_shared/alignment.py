"""为多个标准对齐 Skill 核对既有候选并提供冻结标准详情。"""

from src.skill_runtime.core import Observation, SkillExecutionError
from src.skill_runtime.model import run_model


def run_alignment(context, inputs, contract) -> Observation:
    """核对候选与此前检索结果一致，向对齐 Skill 提供对应的冻结标准描述。"""
    candidates = inputs["standard_candidates"]
    if candidates != context.state.get("standard_candidates"):
        raise SkillExecutionError("alignment must consume actual prior candidates")
    categories = [candidate["category"] for candidate in candidates]
    resolved = {
        **inputs,
        "standard_candidate_details": context.category_catalog.details(categories),
    }
    return run_model(context, resolved, contract)
