"""封装 F66 模型类 Skill 的提示调用、响应解析、证据校验与调用记录。"""

from collections.abc import Mapping
from dataclasses import replace

from src.prompts.observation import observation_messages

from .core import (
    Observation,
    SkillExecutionError,
    decode_observation_object,
    generation_metadata,
)


def _parse_observation(text, contract):
    """检查返回摘要及数据字段，按当前契约构造成功观测。"""
    payload = decode_observation_object(text)
    if set(payload) != {"summary", "data"}:
        raise SkillExecutionError(
            "Skill response must contain exactly summary and data"
        )
    summary = payload.get("summary")
    data = payload.get("data")
    if not isinstance(summary, str) or not summary.strip():
        raise SkillExecutionError("Skill summary must be a non-empty string")
    if not isinstance(data, Mapping):
        raise SkillExecutionError("Skill data must be an object")
    # 输出键必须与声明完全对应，随后逐项检查值是否缺失。
    expected = set(contract.produces)
    missing = sorted(expected - set(data))
    if missing:
        raise SkillExecutionError(f"missing produced keys: {missing}")
    extra = sorted(set(data) - expected)
    if extra:
        raise SkillExecutionError(f"unexpected produced keys: {extra}")
    empty = sorted(key for key in expected if data[key] is None or data[key] == "")
    if empty:
        raise SkillExecutionError(f"produced keys must be non-empty: {empty}")
    return Observation(contract.name, "success", summary.strip(), dict(data))


def validate_evidence(observation, contract):
    """核验通用模型 Skill 声明的证据值是否符合各字段要求。"""
    from src.state.evidence import valid_evidence_value

    for key, value in observation.data.items():
        if not valid_evidence_value(key, value, contract):
            raise SkillExecutionError(f"{key} violates its declared evidence type")


def generate_observation(context, contract, messages, validate=None):
    """调用生成器并校验响应，通过观测或异常保留消息、原文和生成信息。"""
    raw = None
    try:
        raw = context.generate(messages)
        observation = _parse_observation(raw, contract)
        if validate is None:
            validate_evidence(observation, contract)
        else:
            validate(observation)
    # 失败时仍保存发送的消息与原始回复，方便区分后端错误与契约错误。
    except Exception as exc:
        metadata = {
            "messages": messages,
            "raw_response": raw,
            **generation_metadata(context.generate),
        }
        if isinstance(exc, SkillExecutionError):
            exc.metadata = metadata
            raise
        raise SkillExecutionError(str(exc), metadata=metadata) from exc
    return replace(
        observation,
        metadata={
            "messages": messages,
            "raw_response": raw,
            **generation_metadata(context.generate),
        },
    )


def run_model(context, inputs, contract, *, validate=None) -> Observation:
    """执行普通模型 Skill，并按其契约解析输出。"""
    return generate_observation(
        context, contract, observation_messages(contract, inputs), validate
    )
