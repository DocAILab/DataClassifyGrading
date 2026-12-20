"""实现两阶段类别选择，先按标准路径召回候选，再根据候选详情选定类别。"""

from collections.abc import Mapping

from .selection_prompts import (
    SelectionSettings,
    TOP_K_RULE,
    TOP_ONE_RULE,
    TOP_K_RETRY,
    TOP_ONE_RETRY,
    category_messages,
    retry_selection_messages,
    shortlist_messages,
)

from src.skill_runtime.core import (
    Observation,
    SkillExecutionError,
    decode_observation_object,
    generation_metadata,
)


def _attempt_metadata(attempts):
    """汇总本次选择的尝试记录、模型调用次数以及可用的 token 和耗时信息。"""
    last = attempts[-1]
    metadata = {
        "attempts": [dict(item) for item in attempts],
        "model_call_count": len(attempts),
        "messages": last["messages"],
        "raw_response": last.get("raw_response"),
    }
    generations = [item["generation"] for item in attempts]
    # 多次生成的 token 用量与耗时分别累加，用于反映整次选择的成本。
    usages = [
        g["token_usage"]
        for g in generations
        if isinstance(g.get("token_usage"), Mapping)
    ]
    if usages:
        metadata["token_usage"] = {
            key: sum(int(usage.get(key) or 0) for usage in usages)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
    elapsed = [
        g["elapsed_seconds"]
        for g in generations
        if isinstance(g.get("elapsed_seconds"), (int, float))
    ]
    if elapsed:
        metadata["elapsed_seconds"] = sum(float(seconds) for seconds in elapsed)
    return metadata


def _generate_selection(context, messages, settings, parse_data):
    """生成候选或单选结果，解析失败时按本包的尝试次数上限附上纠正反馈。"""
    attempts = []
    # 后端调用失败直接返回异常；只有收到内容而解析失败时才请求修正。
    for index in range(settings.max_attempts):
        try:
            raw = context.generate(messages)
        except Exception as exc:
            attempts.append(
                {
                    "messages": messages,
                    "raw_response": None,
                    "error": str(exc),
                    "generation": generation_metadata(context.generate),
                }
            )
            raise SkillExecutionError(
                f"two-stage Skill generator failed: {exc}",
                metadata=_attempt_metadata(attempts),
            ) from exc
        attempt = {
            "messages": messages,
            "raw_response": raw,
            "generation": generation_metadata(context.generate),
        }
        attempts.append(attempt)
        try:
            payload = decode_observation_object(raw)
            summary = payload.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise SkillExecutionError("two-stage Skill requires a nonempty summary")
            data = parse_data(payload)
        except (ValueError, TypeError, KeyError, SkillExecutionError) as exc:
            attempt["error"] = str(exc)
            if index + 1 == settings.max_attempts:
                raise SkillExecutionError(
                    f"invalid two-stage Skill response: {exc}",
                    metadata=_attempt_metadata(attempts),
                ) from exc
            messages = retry_selection_messages(
                messages, raw, exc, settings.retry_message
            )
        else:
            return summary.strip(), data, _attempt_metadata(attempts)
    raise AssertionError("unreachable")


def select_candidates(context, semantic_query, contract, *, standard_search=False):
    """用字段证据和全目录短编号召回指定数量的类别，保持模型给出的顺序。"""
    catalog = context.category_catalog
    if catalog is None:
        raise SkillExecutionError("two-stage category catalog is not configured")
    settings = SelectionSettings.from_contract(contract, TOP_K_RULE, TOP_K_RETRY)
    # 高频检索入口共用真实定义、显式例子及名称匹配，其他检索保持原有协议。
    options = catalog.selection_options()
    if contract.name in {"SEARCH_STANDARD", "SEARCH_STANDARD_BY_FIELD"}:
        from .standard_lookup import ranking_options

        options = ranking_options(catalog, context.record.field_name, semantic_query)
    messages = shortlist_messages(
        contract,
        context.record,
        semantic_query,
        options,
        context.assemble_evidence(),
        settings,
    )

    def parse_data(payload):
        """校验候选短编号及数量并还原为可写入状态的类别标识及标签。"""
        if set(payload) != {"option_ids", "summary"}:
            raise SkillExecutionError(
                "Top-K response must contain option_ids and summary only"
            )
        ids = catalog.resolve_option_ids(payload["option_ids"], settings.top_k)
        labels = {item["category"]: item for item in catalog.labels()}
        return {"standard_candidates": [labels[category] for category in ids]}

    summary, data, metadata = _generate_selection(
        context, messages, settings, parse_data
    )
    if isinstance(context.state.get("field_metadata"), Mapping):
        metadata.update(
            controller_evidence_assembled=True, topk_evidence_mode="augmented"
        )
    if standard_search:
        metadata.update(
            standard_backend=f"model-catalog-top{settings.top_k}-v1",
            requested_skill=contract.name,
        )
    return Observation(contract.name, "success", summary, data, metadata=metadata)


def select_category(context, inputs, contract):
    """要求消费实际召回的候选，并将最终选择绑定到冻结标准条目。"""
    catalog = context.category_catalog
    if catalog is None:
        raise SkillExecutionError("two-stage category catalog is not configured")
    settings = SelectionSettings.from_contract(contract, TOP_ONE_RULE, TOP_ONE_RETRY)
    prior = context.state.get("standard_candidates")
    if (
        not isinstance(prior, list)
        or inputs.get("candidate_standard_categories") != prior
    ):
        raise SkillExecutionError(
            "Top-1 must consume the actual prior Top-K observation"
        )
    if len(prior) != settings.top_k or any(
        not isinstance(item, Mapping) for item in prior
    ):
        raise SkillExecutionError("Top-1 requires exactly top_k candidate objects")
    ids = [item.get("category") for item in prior]
    try:
        catalog.validate_top_k(ids, settings.top_k)
        details = catalog.option_details(ids)
    except ValueError as exc:
        raise SkillExecutionError(str(exc)) from exc
    all_evidence = inputs["all_available_evidence"]
    available_evidence = context.assemble_evidence()
    # 关闭比较理由时，同时过滤两份单选证据，保留底层共享状态。
    if not context.include_comparison_explanation:
        from .evidence_projection import project_top1_evidence

        comparison = context.state.get("standard_comparison")
        contracts = getattr(context, "skill_contracts", None)
        all_evidence = project_top1_evidence(all_evidence, comparison, contracts)
        available_evidence = project_top1_evidence(
            available_evidence, comparison, contracts
        )
    messages = category_messages(
        contract, all_evidence, details, available_evidence, settings
    )

    def parse_data(payload):
        """校验模型只选择了一个已有候选，取回对应类别和标准条目。"""
        if set(payload) != {"option_id", "summary"}:
            raise SkillExecutionError(
                "Top-1 response must contain option_id and summary only"
            )
        category = catalog.resolve_option_ids([payload["option_id"]], 1)[0]
        if category not in ids:
            raise SkillExecutionError("Top-1 category is outside prior Top-K")
        return {
            "category": category,
            "aligned_standard_entry": catalog.frozen_entry(category),
        }

    summary, data, metadata = _generate_selection(
        context, messages, settings, parse_data
    )
    metadata.update(top1_evidence_mode="all", top1_selection_mode="model")
    return Observation(contract.name, "success", summary, data, metadata=metadata)
