"""金融字段推理的程序入口，为本次运行创建状态并依次调用已实现的阶段。"""

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys

# 直接执行 src/main.py 时也从 framework 根目录解析 src 和 skills 两个包。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from log.run_log import open_run_log
from src.config import DEFAULT_CONFIG, FrameworkConfig, load_config
from src.data.finance import FinanceVal, load_finance_val
from src.stage import run_stage1, run_stage2, run_stage3, run_stage4
from src.stage.common import StageResult
from src.state import InferenceState


@dataclass(frozen=True)
class InferenceResult(StageResult):
    """保留整次运行的顺序轨迹，并按类别索引每个实际进入的阶段。"""

    stages: dict[str, StageResult] = field(default_factory=dict)


def run_inference(
    dataset: FinanceVal | None = None,
    index: int = 0,
    *,
    planner=None,
    generate=None,
    config=None,
    through_stage: int = 4,
    terminal: bool = True,
):
    """对同一字段依次取证、解释、对齐标准并分类分级；可指定最后执行的阶段。"""
    # 在读取配置和数据前打开日志，让启动阶段的问题也能在终端和同一文件中查到。
    with open_run_log(index, terminal=terminal) as log:
        if type(through_stage) is not int or through_stage not in (1, 2, 3, 4):
            raise ValueError("through_stage 须为 1 至 4 的整数")
        settings = (
            config
            if isinstance(config, FrameworkConfig)
            else load_config(config or DEFAULT_CONFIG)
        )
        if dataset is None:
            log.emit("data.load", f"正在加载金融验证集 · {settings.data_dir}")
            dataset = load_finance_val(settings.data_dir)
        if not 0 <= index < len(dataset.records):
            raise IndexError(f"index 必须位于 0 至 {len(dataset.records) - 1} 之间")

        # 为本次字段推理创建状态，阶段执行器将每一步的进度发送给本次运行的日志。
        record = dataset.records[index]
        state = InferenceState(
            record, requestable_fields=dataset.metadata_lookup.requestable_fields
        )
        context = dataset.context_for(record, state=state, generate=generate)
        log.emit(
            "run.field",
            f"已选中字段 {record.field_name} · 领域 {record.domain} · 样本下标 {index}",
            field_name=record.field_name,
            domain=record.domain,
            index=index,
        )
        # 只在上一步完成后才启动下一阶段；即使中途停止，也保留已经提交的证据和日志。
        stages = {}
        runners = (
            ("metadata_acquisition", run_stage1),
            ("semantic_interpretation", run_stage2),
            ("standard_alignment", run_stage3),
            ("evidence_reasoning", run_stage4),
        )
        for category, run_stage in runners[:through_stage]:
            outcome = run_stage(
                context, planner=planner, config=settings, report=log.emit
            )
            stages[category] = outcome
            if outcome.status != "completed":
                break
        result = InferenceResult(
            status=outcome.status,
            plan=tuple(call for stage in stages.values() for call in stage.plan),
            steps=tuple(step for stage in stages.values() for step in stage.steps),
            error=outcome.error,
            stages=stages,
        )
        if through_stage == 4 and result.status == "completed":
            category = state["category"]
            grade = state["grading_level"]
            log.emit(
                "run.prediction",
                f"字段 {record.field_name} · {category} · {grade}",
                category=category,
                grading_level=grade,
            )
        log.finish(result.status, attempted_steps=len(result.steps), error=result.error)
        return context, result


def main(argv=None, *, default_through_stage=4):
    """运行单条推理，并输出各阶段轨迹与成功完成的分类分级结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="框架 YAML 配置文件"
    )
    parser.add_argument(
        "--index", type=int, default=0, help="字段在 Val422 原文件中的下标，从 0 开始"
    )
    parser.add_argument(
        "--through-stage",
        type=int,
        choices=(1, 2, 3, 4),
        default=default_through_stage,
        help="最后执行的阶段：1 元数据获取，2 语义解释，3 标准对齐，4 分类分级",
    )
    args = parser.parse_args(argv)
    try:
        context, result = run_inference(
            index=args.index, config=args.config, through_stage=args.through_stage
        )
    except IndexError as exc:
        parser.error(str(exc))
    # 完整的 Skill 观测只输出一次，阶段摘要方便定位停止的位置。
    output = {
        "status": result.status,
        "plan": result.plan,
        "steps": [asdict(step) for step in result.steps],
        "error": result.error,
        "stages": {
            name: {
                "status": stage.status,
                "planned_steps": len(stage.plan),
                "attempted_steps": len(stage.steps),
                "error": stage.error,
            }
            for name, stage in result.stages.items()
        },
        "semantics": context.state["available_evidence"]["semantics"],
        "standard_candidates": context.state.get("standard_candidates", []),
        "final_result": context.state.get("final_result")
        if result.status == "completed" and args.through_stage == 4
        else None,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 1 if result.status == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
