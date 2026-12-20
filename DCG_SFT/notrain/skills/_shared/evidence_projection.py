"""为候选单选 Skill 构造可选的去比较理由证据视图。"""

from collections.abc import Mapping
from copy import deepcopy

from src.state.evidence import available_contracts


def project_top1_evidence(evidence, comparison_reason, contracts=None):
    """构造单选阶段专用的证据副本，按来源移除候选比较理由及其别名。"""
    omitted = object()
    catalog = available_contracts(contracts)
    comparators = {
        spec.name for spec in catalog.values() if "standard_comparison" in spec.produces
    }
    # 同名或同值的独立证据仍可用于选择，需要区分其产生来源。
    independent_keys = {
        key
        for spec in catalog.values()
        if spec.dsl
        in ("semantic_interpretation", "standard_alignment", "evidence_reasoning")
        and spec.name not in comparators
        for key in spec.produces
    }

    def project(value, protected=False):
        """递归处理字典和列表，保留原始事实及独立证据，省略比较结论。"""
        if protected:
            return deepcopy(value)
        if isinstance(value, Mapping):
            provenance = value.get("provenance")
            source = provenance if isinstance(provenance, str) else None
            if value.get("value") == comparison_reason and (
                source in comparators
                or value.get("role") == "comparison_inference"
                and source not in catalog
            ):
                return omitted
            protected = (
                protected
                or value.get("role") == "raw_fact"
                or (source in catalog and source not in comparators and "role" in value)
            )
            if protected:
                return deepcopy(value)
            result = {}
            for key, item in value.items():
                if key == "standard_comparison":
                    continue
                projected = project(
                    item,
                    protected
                    or key in ("metadata", "observations")
                    or key in independent_keys,
                )
                if projected is not omitted:
                    result[key] = projected
            return result
        if isinstance(value, list):
            return [
                item
                for original in value
                if (item := project(original, protected)) is not omitted
            ]
        if (
            not protected
            and isinstance(comparison_reason, str)
            and value == comparison_reason
        ):
            return omitted
        return deepcopy(value)

    result = project(evidence)
    return {} if result is omitted else result
