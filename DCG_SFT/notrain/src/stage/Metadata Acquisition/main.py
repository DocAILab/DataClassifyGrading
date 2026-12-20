"""执行 Stage 1：由 Planner 在元数据类 Skill 中规划取证步骤，逐步发布字段证据。"""

from pathlib import Path
import sys

# 兼容直接运行本文件时的包路径，与统一入口使用相同的 framework 根目录。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from log.run_log import ignore_event
from src.chat import chat_generator
from src.prompts.stage1 import planner_messages
from src.skill_runtime.context import SkillContext
from src.skill_runtime.metadata import present
from src.stage.common import Stage, StageResult, plan_program, skill_entries
from src.stage.common import StageStep as StageStep
from src.state.metadata import metadata_settings, possible_outputs, resolve_inputs


CATEGORY = "metadata_acquisition"
SKILL_DIR = Path(__file__).resolve().parents[3] / "skills" / CATEGORY
INITIAL_INPUTS = {"current_record", "domain", "field_name", "target_field"}


def _skill_entries():
    """从本次运行指定的元数据目录加载 Skill。"""
    return skill_entries(CATEGORY, SKILL_DIR)


def _plan(context, entries, limits, planner):
    """按元数据包的声明处理缺失属性选项及可展开的原始属性。"""
    available = INITIAL_INPUTS | {
        key for key, value in context.state.items() if present(value)
    }
    choices = {}
    for name, entry in entries.items():
        key = metadata_settings(entry.contract).get("missing_choice")
        if key:
            choices[name] = {key: context.metadata_lookup.requestable_fields}
    return plan_program(
        context,
        entries,
        limits,
        planner,
        messages_for=planner_messages,
        available_inputs=available,
        possible_outputs=possible_outputs,
        literal_choices=choices,
    )


def run_stage1(
    context: SkillContext, *, planner=None, config=None, report=ignore_event
) -> StageResult:
    """对当前字段执行元数据阶段，并把实时进度发送给调用方。"""
    stage = Stage(
        category=CATEGORY,
        title="Stage 1 元数据获取",
        load_entries=_skill_entries,
        model_factory=chat_generator,
        plan=_plan,
        resolve_inputs=resolve_inputs,
    )
    return stage.run(context, planner=planner, config=config, report=report)


def main(argv=None):
    """从统一入口准备数据和状态，默认只执行元数据获取阶段。"""
    from src.main import main as run_cli

    return run_cli(argv, default_through_stage=1)


if __name__ == "__main__":
    raise SystemExit(main())
