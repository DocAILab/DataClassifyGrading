"""执行第三阶段，使用语义证据检索并对齐金融分类标准。"""

from pathlib import Path
import sys

# 直接运行本文件时也通过统一入口依次执行前三个阶段。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from log.run_log import ignore_event
from src.chat import chat_generator
from src.prompts.stage3 import planner_messages
from src.skill_runtime.context import SkillContext
from src.stage.common import Stage, StageResult, plan_program, skill_entries
from src.state.alignment import (
    CATEGORY,
    exposed_inputs,
    possible_outputs,
    resolve_inputs,
)
from src.state.semantic import visible_evidence


SKILL_DIR = Path(__file__).resolve().parents[3] / "skills" / CATEGORY


def _skill_entries():
    """逐次加载标准检索与对齐目录，允许安装或替换同类 Skill。"""
    return skill_entries(CATEGORY, SKILL_DIR)


def _plan(context, entries, limits, planner):
    """预检整份计划，确保阶段结束时有可供正式选类使用的真实标准候选。"""
    if context.category_catalog is None:
        raise ValueError("缺少分类标准目录")
    available = exposed_inputs(context)
    protected = visible_evidence(context)["evidence_roles"]
    has_candidates = "standard_candidates" in available
    aligned = "aligned_standard_candidates" in available

    def outputs(contract, arguments):
        """对每步模拟发布目录结果和派生依赖，并保护上游状态。"""
        nonlocal has_candidates, aligned
        provided = possible_outputs(contract, protected)
        if "standard_candidates" in provided:
            if aligned:
                raise ValueError("对齐后重新检索会使已有对齐依据失效")
            has_candidates = True
        if not has_candidates:
            provided.discard("aligned_standard_candidates")
        if "aligned_standard_candidates" in provided:
            aligned = True
        return provided

    plan = plan_program(
        context,
        entries,
        limits,
        planner,
        messages_for=planner_messages,
        available_inputs=available,
        possible_outputs=outputs,
    )
    if not has_candidates:
        raise ValueError("标准对齐计划必须取得 standard_candidates")
    return plan


def run_stage3(
    context: SkillContext, *, planner=None, config=None, report=ignore_event
) -> StageResult:
    """使用前两阶段共享的上下文，依次提交检索和对齐观测。"""
    stage = Stage(
        category=CATEGORY,
        title="Stage 3 标准检索与对齐",
        load_entries=_skill_entries,
        model_factory=chat_generator,
        plan=_plan,
        resolve_inputs=resolve_inputs,
    )
    return stage.run(context, planner=planner, config=config, report=report)


def main(argv=None):
    """从统一入口完成元数据获取、语义解释和标准对齐。"""
    from src.main import main as run_cli

    return run_cli(argv, default_through_stage=3)


if __name__ == "__main__":
    raise SystemExit(main())
