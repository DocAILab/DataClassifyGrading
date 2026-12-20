"""在本地归纳同表字段集合，只将汇总统计和库表级信息交给上下文模型。"""

from collections import Counter
import re

from skills._shared.name_translation import container_context, name_context
from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


def group_profile(names):
    """按不同列累计共用片段，过滤完整名称、单列特有词和纯数字，避免暴露单列。"""
    visible = set(names.get("neighbor_names", ()))
    excluded = {s.casefold() for s in visible}
    excluded.add(names.get("field_name", "").casefold())
    counts = Counter()
    for name in visible:
        # 同一片段在一个名称中重复出现只计一次，统计不依赖列的返回顺序。
        terms = {s.casefold() for s in re.findall(r"[^\W_]+", name)}
        counts.update(s for s in terms if len(s) >= 2 and not s.isnumeric() and s not in excluded)
    shared = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {
        "visible_count": len(visible),
        "shared_terms": {s: n for s, n in shared[:12] if n >= 2},
    }


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """读取第 1 阶段的可见名称，在构造模型请求前完成聚合。"""
    profile = group_profile(name_context(context))
    if profile["visible_count"] < 2:
        note = "同表可见名称不足两个，无法判断集合的共同特征。"
        return Observation(contract.name, "success", note, {"context_field_semantics": note})

    # 只透传来自业务或库表层的解释，不传原始邻居列表和任何目标字段信息。
    payload = container_context(context)
    for key in ("domain_semantics", "database_semantics", "table_semantics"):
        if key in inputs:
            payload[key] = inputs[key]
    return run_model(context, {**payload, "group_profile": profile}, contract)
