"""从已公开的元数据、语义和冻结标准构造第三阶段输入，并核对候选与对齐观测。"""

from collections.abc import Mapping

from src.skill_runtime.core import SkillExecutionError

from .evidence import available_contracts, valid_evidence_value
from .metadata import canonical_reference
from .semantic import public_output, visible_evidence


CATEGORY = "standard_alignment"
_CATALOG_OUTPUTS = {"standard_candidates", "aligned_standard_entry"}
_ALIASES = {
    "semantic_query",
    "semantic_evidence",
    "current_semantic_state",
    "context_semantics",
    "previous_standard_results",
    "aligned_standard_candidates",
}


def _validate_candidates(context, rows, contract):
    """依据生产包声明的候选数，逐项核对标准类别、显示名称、顺序与唯一性。"""
    catalog = context.category_catalog
    if catalog is None or not isinstance(rows, list) or not rows:
        raise SkillExecutionError("标准目录或候选列表缺失")
    if not all(isinstance(row, Mapping) for row in rows):
        raise SkillExecutionError("标准候选必须是类别与标签对象")
    ids = [row.get("category") for row in rows]
    count = contract.settings.get("top_k", len(rows))
    if type(count) is not int:
        raise SkillExecutionError("候选数必须为正整数")
    catalog.validate_top_k(ids, count)
    labels = {item["category"]: item for item in catalog.labels()}
    if rows != [labels[key] for key in ids]:
        raise SkillExecutionError("标准候选和目录标签不一致")


def candidates(context):
    """读取本字段实际检索到的候选；从快照恢复时同样核对来源包及冻结目录。"""
    if "standard_candidates" not in context.state:
        return None
    source = context.state["_provenance"].get("standard_candidates")
    contracts = available_contracts(context.skill_contracts, sources=[source])
    spec = contracts.get(source)
    if not spec or spec.dsl != CATEGORY or "standard_candidates" not in spec.produces:
        raise SkillExecutionError("标准候选缺少真实的标准检索来源")
    rows = context.state["standard_candidates"]
    _validate_candidates(context, rows, spec)
    return rows


def validate_observation(context, observation, contract):
    """原子提交前校验目录产物，其他对齐证据遵循包声明的类型协议。"""
    data = observation.data
    if "standard_candidates" in data:
        _validate_candidates(context, data["standard_candidates"], contract)
    if "aligned_standard_entry" in data:
        rows = data.get("standard_candidates") or candidates(context)
        entry = data["aligned_standard_entry"]
        category = entry.get("category") if isinstance(entry, Mapping) else None
        if not rows or category not in {row["category"] for row in rows}:
            raise SkillExecutionError("对齐条目必须属于本次实际召回的候选")
        if entry != context.category_catalog.frozen_entry(category):
            raise SkillExecutionError("对齐条目与冻结标准不一致")
    for key in data.keys() - _CATALOG_OUTPUTS:
        if not valid_evidence_value(key, data[key], contract):
            raise SkillExecutionError(f"{key} 不符合标准对齐证据的类型要求")


def exposed_inputs(context):
    """保留前两阶段的证据边界；按实际取得的候选和对齐状态生成依赖别名。"""
    view = visible_evidence(context)
    semantics = view["semantic_evidence"]
    values = {
        **view["metadata_observations"],
        **view["visible_metadata"],
        **semantics,
        "domain": view["domain"],
        "semantic_query": semantics or view["visible_metadata"],
    }
    if semantics:
        values["semantic_evidence"] = semantics
        values["current_semantic_state"] = semantics
        if "context_field_semantics" in semantics:
            values.setdefault("context_semantics", semantics["context_field_semantics"])
    rows = candidates(context)
    if rows:
        values["standard_candidates"] = rows
        values["previous_standard_results"] = rows
    # 只将已核实来源的标准观测提供给后续步骤，查询改写本身不属于对齐结果。
    evidence = context.state.assemble_evidence(
        context.skill_contracts, categories={CATEGORY}
    )
    alignments = evidence["alignments"]
    values.update(alignments)
    comparisons = {
        key: value
        for key, value in alignments.items()
        if key != "refined_semantic_query"
    }
    if comparisons and rows:
        ids = [row["category"] for row in rows]
        values["aligned_standard_candidates"] = {
            "candidates": context.category_catalog.details(ids),
            "alignments": comparisons,
        }
    return values


def possible_outputs(contract, protected):
    """预检真实产物和派生输入，禁止覆盖上游事实或越过本阶段写入最终类别。"""
    outputs = set(contract.produces)
    for key in outputs - _CATALOG_OUTPUTS:
        if not public_output(key) or key in protected or key in _ALIASES:
            raise ValueError(f"{contract.name} 不可覆盖保留字段 {key}")
    if "standard_candidates" in outputs:
        outputs.add("previous_standard_results")
    if set(contract.produces) - _CATALOG_OUTPUTS - {"refined_semantic_query"}:
        outputs.add("aligned_standard_candidates")
    return outputs


def resolve_inputs(contract, arguments, context, state):
    """执行前重新绑定真实输入；显式参数必须引用已提交的同名证据。"""
    if contract.dsl != CATEGORY or state is not context.state:
        raise SkillExecutionError("标准对齐的角色或状态不匹配")
    allowed = contract.required_inputs + contract.optional_inputs
    if not isinstance(arguments, Mapping) or not arguments.keys() <= set(allowed):
        raise SkillExecutionError("标准对齐包含未声明的参数")
    values = exposed_inputs(context)
    resolved = {}
    for key in allowed:
        if key not in contract.required_inputs and key not in arguments:
            continue
        if key not in values:
            raise SkillExecutionError(f"未取得标准对齐所需的 {key}")
        if key in arguments and arguments[key] != canonical_reference(key):
            raise SkillExecutionError(f"{key} 必须使用规范引用")
        resolved[key] = values[key]
    return resolved
