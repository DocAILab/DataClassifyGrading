"""执行 Stage 2：依据当前字段已公开的证据，从语义解释 Skill 中规划并执行解释步骤。"""

from pathlib import Path
import sys

# 兼容直接运行本文件时的包路径，与统一入口使用相同的 framework 根目录。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from log.run_log import ignore_event
from src.chat import chat_generator
from src.prompts.stage2 import planner_messages
from src.skill_runtime.context import SkillContext
from src.stage.common import Stage, StageResult, plan_program, skill_entries
from src.state.semantic import public_output, resolve_inputs, visible_evidence


CATEGORY = "semantic_interpretation"
SKILL_DIR = Path(__file__).resolve().parents[3] / "skills" / CATEGORY


def _skill_entries():
    """从本次运行指定的语义解释目录加载 Skill。"""
    return skill_entries(CATEGORY, SKILL_DIR)


def _plan(context, entries, limits, planner):
    """从本字段当前可绑定的输入开始，按计划顺序逐步检查依赖。"""
    view = visible_evidence(context)
    acquired = view["metadata_observations"]

    def possible_outputs(contract, arguments):
        """保留已取得的原始观测，包括上游扩展包自定义的产物键。"""
        reserved = [
            key
            for key in contract.produces
            if not public_output(key) or key in acquired
        ]
        if reserved:
            raise ValueError(
                f"{contract.name} 声明了语义阶段不可写入的产物：{reserved}"
            )
        return contract.produces

    return plan_program(
        context,
        entries,
        limits,
        planner,
        messages_for=planner_messages,
        available_inputs=view["evidence_roles"],
        possible_outputs=possible_outputs,
    )


def run_stage2(
    context: SkillContext, *, planner=None, config=None, report=ignore_event
) -> StageResult:
    """在元数据阶段使用的同一状态上发布语义观测。"""
    stage = Stage(
        category=CATEGORY,
        title="Stage 2 语义解释",
        load_entries=_skill_entries,
        model_factory=chat_generator,
        plan=_plan,
        resolve_inputs=resolve_inputs,
    )
    return stage.run(context, planner=planner, config=config, report=report)


def main(argv=None):
    """经统一入口先获取元数据，再对同一字段执行语义解释。"""
    from src.main import main as run_cli

    return run_cli(argv, default_through_stage=2)


if __name__ == "__main__":
    raise SystemExit(main())
