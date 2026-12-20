"""识别字段所属的业务实体。"""

from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """依据领域和字段名推测业务实体，可用词元辅助区分客户、账户、证件、交易等对象。"""
    return run_model(context, inputs, contract)
