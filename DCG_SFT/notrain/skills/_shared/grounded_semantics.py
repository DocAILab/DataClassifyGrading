"""共用字段原文摘录协议，按当前 Skill 的输出键生成并核实结构化观测。"""

from copy import deepcopy
import json

from src.skill_runtime.core import Observation
from src.skill_runtime.model import generate_observation


def grounded_messages(contract, resolved, context):
    """按摘录协议构造提示，只呈现显式输入和已取得的字段上下文。"""
    (output_key,) = contract.produces
    system = (
        f"Execute only the selected Skill {contract.name}.\n"
        f"Versioned contract:\n{contract.body}\n"
        "Use only resolved_inputs and the explicitly declared grounding_context from already acquired raw metadata. "
        "Return exactly summary and data. summary must equal the status string. "
        "The produced value must be an object with exactly schema,status,field_name,description,source_consistency. "
        'schema="grounded-source-v1"; field_name must copy grounding_context.field_name; '
        'source_consistency="not_adjudicated" always. If grounding_context contains a real field_description, '
        'status="observed_description" and description must copy that entire original string exactly. '
        'Otherwise status="unknown" and description=null. No guessed expansion, translation, paraphrase, '
        "candidate meanings, extra keys or assertion that name and description agree/conflict. "
        "Observed description is a source observation, not semantic truth or verified consistency. "
        "Do not retrieve hidden metadata, labels, registry outcomes or future observations."
    )
    payload = {
        "skill": contract.name,
        "resolved_inputs": deepcopy(resolved),
        "grounding_context": deepcopy(context),
        "grounding_protocol": "extractive-grounded-source-v1",
        "output_schema": {
            "summary": "same as status",
            "data": {
                output_key: {
                    "schema": "grounded-source-v1",
                    "status": "observed_description or unknown",
                    "field_name": "copy exact context field_name",
                    "description": "exact context description or null",
                    "source_consistency": "not_adjudicated",
                }
            },
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def validate_value(value, context):
    """核对字段标识、摘录协议与说明全文；说明缺失时仅接受未知状态。"""
    keys = {"schema", "status", "field_name", "description", "source_consistency"}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(
            "grounded evidence requires exact typed fields; free interpretation prohibited"
        )
    if (
        value["schema"] != "grounded-source-v1"
        or value["source_consistency"] != "not_adjudicated"
    ):
        raise ValueError("grounding schema or non-adjudication status differs")
    if (
        not isinstance(context.get("field_name"), str)
        or not context["field_name"].strip()
        or value["field_name"] != context["field_name"]
    ):
        raise ValueError("grounded field identity differs")
    # 说明存在时逐字匹配；空说明与缺失占位符走未知分支。
    desc = context.get("field_description")
    observed = (
        isinstance(desc, str)
        and bool(desc.strip())
        and desc.strip().casefold() not in ("none", "null", "n/a", "nan")
    )
    if observed:
        if value["status"] != "observed_description" or value["description"] != desc:
            raise ValueError(
                "grounded description must equal entire actual acquired description"
            )
    elif value["status"] != "unknown" or value["description"] is not None:
        raise ValueError("absent acquired description permits unknown only")
    return True


def valid_shape(value):
    """以返回值自身的字段名与说明检查摘录结构，供已有证据的类型筛选使用。"""
    try:
        if not isinstance(value, dict):
            return False
        validate_value(
            value,
            {
                "field_name": value.get("field_name"),
                "field_description": value.get("description"),
            },
        )
    except (ValueError, TypeError):
        return False
    return True


def describe_evidence_role(value):
    """区分已取得的来源描述与尚待确认的假设，并标记原文语义尚未核验。"""
    if not valid_shape(value):
        return {}
    role = (
        "source_anchored_description"
        if value["status"] == "observed_description"
        else "unresolved_hypothesis"
    )
    return {"role": role, "semantic_consistency_verified": False}


def validate_observation(observation, context):
    """核对对应 Skill 的摘录结果，并要求外层摘要与摘录状态相同。"""
    (key,) = observation.data
    value = observation.data[key]
    validate_value(value, context)
    if observation.summary != value["status"]:
        raise ValueError("summary must equal the grounded status, not free prose")
    return observation


def run_grounded(context, inputs, contract) -> Observation:
    """从已获取的原始属性构造字段上下文，执行要求引用原文的语义 Skill。"""
    acquired = context.acquired_raw()
    fields = ("field_name", "field_description", "table_name", "table_description")
    grounding = {key: acquired[key] for key in fields if key in acquired}
    messages = grounded_messages(contract, inputs, grounding)

    def validate(observation):
        """核对生成结果引用了本轮实际取得的字段描述。"""
        validate_observation(observation, grounding)

    return generate_observation(context, contract, messages, validate)
