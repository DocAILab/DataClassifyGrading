"""核验已冻结的分类分级证据并生成最终结果。"""

from collections.abc import Mapping

from src.skill_runtime.core import Observation, SkillExecutionError, skill


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """核对候选列表、已选类别和标准等级，返回最终类别与敏感等级。"""
    catalog = context.category_catalog
    if catalog is None:
        raise SkillExecutionError("two-stage category catalog is not configured")
    # 终局只能采用当前状态持有的最终证据快照。
    evidence = inputs.get("final_evidence_state")
    if not isinstance(evidence, Mapping) or evidence != context.state.get(
        "final_evidence_state"
    ):
        raise SkillExecutionError(
            "finalizer must consume the frozen final evidence state"
        )
    category = evidence.get("category")
    level = evidence.get("grading_level")
    aligned = evidence.get("aligned_standard_entry")
    candidates = evidence.get("standard_candidates")
    if not isinstance(category, str) or not isinstance(level, str):
        raise SkillExecutionError("final evidence is missing category or grading level")
    if category != context.state.get("category") or level != context.state.get(
        "grading_level"
    ):
        raise SkillExecutionError(
            "final evidence differs from the selected category or level"
        )
    # 先核对标准条目中的类别和等级，再检查类别属于先前召回的候选。
    if (
        not isinstance(aligned, Mapping)
        or (aligned.get("category") or aligned.get("category_id")) != category
        or aligned.get("grading_level") != level
    ):
        raise SkillExecutionError("final evidence disagrees with the aligned entry")
    if not isinstance(candidates, list) or not any(
        isinstance(item, Mapping)
        and (item.get("category") or item.get("category_id")) == category
        for item in candidates
    ):
        raise SkillExecutionError("selected category is absent from frozen Top-K")
    # 发布结果前，再以冻结目录中该类别的正式等级复核一次。
    try:
        entry = catalog.frozen_entry(category)
    except ValueError as exc:
        raise SkillExecutionError(str(exc)) from exc
    if entry.get("grading_level") != level:
        raise SkillExecutionError("selected level disagrees with frozen Registry")
    return Observation(
        contract.name,
        "success",
        "Bound final result to the selected category and frozen grading level",
        {"final_result": {"category": category, "grading_level": level}},
        metadata={"controller_bound_terminal": True},
    )
