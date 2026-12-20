"""从真实同表候选中选择上下文字段。"""

from src.skill_runtime.core import Observation, SkillExecutionError, skill
from skills._shared.metadata import scoped_fields
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """核对候选清单与当前表一致，再调用模型选择有助于解释目标字段的邻居。"""
    scoped_fields(context, inputs)
    actual = context.metadata_lookup.table_fields(context.record)
    if inputs["table_fields"] != actual:
        raise SkillExecutionError(
            "context selection must consume actual same-table candidates"
        )

    def validate_selection(observation):
        """逐个核对模型选中的字段名确实属于当前记录的同表候选。"""
        context.metadata_lookup.expand(
            context.record, observation.data["selected_context_fields"]
        )

    return run_model(context, inputs, contract, validate=validate_selection)
