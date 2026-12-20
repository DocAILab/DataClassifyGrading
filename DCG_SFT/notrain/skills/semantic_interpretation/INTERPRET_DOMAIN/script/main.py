"""只用行业和已经取得的库表名称推测业务领域，隔离列级输入。"""

from skills._shared.name_translation import container_context
from src.skill_runtime.core import Observation, skill
from src.skill_runtime.model import run_model


@skill(__file__)
def run(context, inputs, contract) -> Observation:
    """从共享状态按白名单组装领域请求，避免传入原始表结构和下游推测。"""
    return run_model(context, container_context(context), contract)
