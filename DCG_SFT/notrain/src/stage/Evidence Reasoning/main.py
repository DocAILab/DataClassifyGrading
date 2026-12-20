"""执行 Stage 4：按证据推理计划从标准候选中选定类别并核验敏感等级。"""

from pathlib import Path
import sys

# 直接执行阶段文件时，也从统一入口创建字段上下文并运行前序阶段。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from log.run_log import ignore_event
from src.chat import chat_generator
from src.prompts.stage4 import planner_messages
from src.skill_runtime.context import SkillContext
from src.stage.common import Stage, StageResult, plan_program, skill_entries
from src.state.reasoning import (
    CATEGORY_ALIASES,
    DECISION,
    SELECTION,
    exposed_inputs,
    resolve_inputs,
)
from src.state.semantic import public_output


CATEGORY = "evidence_reasoning"
SKILL_DIR = Path(__file__).resolve().parents[3] / "skills" / CATEGORY


def _skill_entries():
    """装载本轮可用的证据推理包。"""
    return skill_entries(CATEGORY, SKILL_DIR)


def _plan(context, entries, limits, planner):
    """预检完整计划，要求本次规划能同时确定候选类别、标准条目和等级。"""
    inputs = exposed_inputs(context)
    produced = set()
    terminal = False

    def possible_outputs(contract, arguments):
        """依据声明检查推理顺序，随后开放本步能提供的派生输入。"""
        nonlocal terminal
        if terminal:
            raise ValueError("终审 Skill 必须是最后一步")
        terminal = contract.terminal
        outputs = set(contract.produces)
        for key in outputs - DECISION:
            if not public_output(key) or key in inputs or key in CATEGORY_ALIASES:
                raise ValueError(f"推理步骤不能覆盖已有证据：{key}")
        if outputs & produced & DECISION:
            raise ValueError("同一计划不能重复判定类别或等级")
        if outputs & SELECTION:
            if not SELECTION <= outputs:
                raise ValueError("选类步骤须一并绑定对应的标准条目")
            outputs.update(CATEGORY_ALIASES)
        if "grading_level" in outputs:
            if "category" not in produced | outputs:
                raise ValueError("分级前必须先选择类别")
            outputs.update(("grading_level_candidate", "final_evidence_state"))
        if "final_result" in outputs and "grading_level" not in produced | outputs:
            raise ValueError("终审前必须先完成分级")
        produced.update(outputs)
        return outputs

    steps = plan_program(
        context,
        entries,
        limits,
        planner,
        messages_for=planner_messages,
        available_inputs=inputs,
        possible_outputs=possible_outputs,
    )
    if not {"category", "grading_level"} <= produced:
        raise ValueError("证据推理计划必须同时产出 category 和 grading_level")
    return steps


def run_stage4(
    context: SkillContext, *, planner=None, config=None, report=ignore_event
) -> StageResult:
    """在同一字段状态上执行最终决策，并保留每一步的实际观测。"""
    stage = Stage(
        category=CATEGORY,
        title="Stage 4 证据推理与最终判定",
        load_entries=_skill_entries,
        model_factory=chat_generator,
        plan=_plan,
        resolve_inputs=resolve_inputs,
    )
    return stage.run(context, planner=planner, config=config, report=report)


def main(argv=None):
    """从程序入口运行完整的四阶段推理。"""
    from src.main import main as run_cli

    return run_cli(argv, default_through_stage=4)


if __name__ == "__main__":
    raise SystemExit(main())
