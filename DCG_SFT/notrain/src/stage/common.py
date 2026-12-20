"""按当前阶段的 Skill 契约校验计划、顺序执行并记录每次状态提交。"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
import json
from time import perf_counter

from log.run_log import elapsed_ms, ignore_event, report_outcome
from src.config import DEFAULT_CONFIG, FrameworkConfig, load_config
from src.prompts.replan import correction_messages
from src.skill_runtime.core import Observation, discover_skills
from src.state.metadata import canonical_reference


@dataclass(frozen=True)
class StageStep:
    """记录实际尝试的 Skill、规划参数，以及执行后得到的观测或错误。"""

    tool: str
    arguments: dict
    observation: Observation | None = None
    error: str | None = None


@dataclass(frozen=True)
class StageResult:
    """保留通过校验的完整计划和实际尝试的步骤。"""

    status: str
    plan: tuple[dict, ...] = ()
    steps: tuple[StageStep, ...] = ()
    error: str | None = None


def skill_entries(category, directory):
    """逐次发现当前角色的入口，校验每个包声明的角色。"""
    entries = discover_skills(directory)
    if any(entry.contract.dsl != category for entry in entries.values()):
        raise ValueError(f"{category} 目录中存在其他角色的 Skill：{directory}")
    if not entries:
        raise ValueError(f"{category} Skill 目录为空：{directory}")
    return entries


def _unique_keys(pairs):
    """拒绝重复 JSON 键，保证执行的工具和参数具有唯一解释。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"计划包含重复键：{key}")
        result[key] = value
    return result


def plan_program(
    context,
    entries,
    limits,
    planner,
    *,
    messages_for,
    available_inputs,
    possible_outputs,
    literal_choices=None,
):
    """只向 Planner 提交本类契约，逐步预检输入来源，整份计划通过后才交给执行器。"""
    specs = [entry.contract for entry in entries.values()]
    literal_choices = literal_choices or {}
    keys = {
        key
        for spec in specs
        for key in (*spec.required_inputs, *spec.optional_inputs)
        if key not in literal_choices.get(spec.name, {})
    }
    references = {key: canonical_reference(key) for key in sorted(keys)}
    raw = planner(messages_for(context, specs, limits, references))
    if not isinstance(raw, str):
        raise ValueError("Planner 必须返回 JSON 文本")
    # 兼容模型在完整 JSON 外包裹的一对 Markdown 围栏，保留重复键检查。
    lines = raw.strip().splitlines()
    if (
        len(lines) >= 3
        and lines[0].lower() in {"```json", "```"}
        and lines[-1] == "```"
    ):
        raw = "\n".join(lines[1:-1])
    document = json.loads(raw, object_pairs_hook=_unique_keys)
    if not isinstance(document, dict) or set(document) != {"program"}:
        raise ValueError("Planner 必须返回只含 program 的对象")
    steps = document["program"]
    if (
        not isinstance(steps, list)
        or not limits.min_skills <= len(steps) <= limits.max_skills
    ):
        raise ValueError(f"计划须包含 {limits.min_skills} 至 {limits.max_skills} 步")

    available = set(available_inputs)
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"tool", "arguments"}:
            raise ValueError("计划的每一步只能含 tool 和 arguments")
        name, args = step["tool"], step["arguments"]
        if not isinstance(name, str) or name not in entries:
            raise ValueError(f"非本阶段 Skill：{name!r}")
        spec = entries[name].contract
        if not isinstance(args, dict) or not set(args) <= set(
            spec.required_inputs + spec.optional_inputs
        ):
            raise ValueError(f"{name} 包含未声明的参数")
        needed = set(spec.required_inputs) | args.keys()
        choices = literal_choices.get(name, {})
        if missing := needed - available - choices.keys():
            raise ValueError(f"{name} 缺少可产生输入的前序步骤：{sorted(missing)}")
        for key in needed:
            if key in choices:
                if args.get(key) not in choices[key]:
                    raise ValueError(f"{name}.{key} 需要显式指定允许的属性名")
            elif key in args and args[key] != references[key]:
                raise ValueError(f"{name}.{key} 只能使用规范引用 {references[key]}")
        available.update(possible_outputs(spec, args))
    return tuple(steps)


@dataclass(frozen=True)
class Stage:
    """一个阶段提供自己的候选目录、规划和参数绑定，共用同一套执行与日志流程。"""

    category: str
    title: str
    load_entries: Callable
    model_factory: Callable
    plan: Callable
    resolve_inputs: Callable

    def run(self, context, *, planner=None, config=None, report=ignore_event):
        """记录阶段起止；发现、配置或中断异常交由调用方处理。"""
        started = perf_counter()
        trace = []
        report = partial(report, stage=self.category)
        report("stage.start", f"{self.title}开始")
        status, error = "interrupted", None
        try:
            result = self._execute(context, planner, config, report, trace)
            status, error = result.status, result.error
            return result
        except (Exception, KeyboardInterrupt) as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            error = str(exc) or type(exc).__name__
            raise
        finally:
            detail = f"已尝试 {len(trace)} 步"
            if error:
                detail += f" · {error}"
            report_outcome(
                report,
                "stage.end",
                self.title,
                started,
                status,
                detail,
                attempted_steps=len(trace),
                error=error,
            )

    def _execute(self, context, planner, config, report, trace):
        """登记实际发现的契约，一次性规划，再绑定和执行每个调用。"""
        settings = (
            config
            if isinstance(config, FrameworkConfig)
            else load_config(config or DEFAULT_CONFIG)
        )
        limits = settings.stages[self.category]
        entries = self.load_entries()
        skill_model = (
            context.generate
            if context.generate is not None
            else self.model_factory(settings.model)
        )
        plan_model = planner if planner is not None else skill_model
        started = perf_counter()
        report(
            "plan.start",
            f"{self.title}正在规划，从 {len(entries)} 个 Skill 中选择 "
            f"{limits.min_skills}–{limits.max_skills} 步。",
            available_skills=len(entries),
            min_skills=limits.min_skills,
            max_skills=limits.max_skills,
        )
        try:
            context.skill_contracts.update(
                {name: entry.contract for name, entry in entries.items()}
            )
            active = replace(context, generate=skill_model)
            # 仅对配置启用的模型重新规划。每次重建阶段预检状态，尚未执行任何 Skill。
            previous = None
            feedback = None

            def propose(messages):
                """记录本次模型输出，用于下一次修正失败的计划。"""
                nonlocal previous
                if feedback is not None:
                    messages = correction_messages(messages, previous, feedback)
                previous = plan_model(messages)
                return previous

            retries = getattr(plan_model, "plan_retries", 0)
            if type(retries) is not int:
                retries = 0
            for attempt in range(retries + 1):
                try:
                    plan = self.plan(active, entries, limits, propose)
                    break
                except ValueError as exc:
                    if attempt >= retries or not isinstance(previous, str):
                        raise
                    feedback = str(exc)
                    report(
                        "plan.retry",
                        f"计划预检失败，重新规划 · {feedback}",
                        level="warning",
                    )
        except (Exception, KeyboardInterrupt) as exc:
            error = str(exc) or type(exc).__name__
            interrupted = isinstance(exc, KeyboardInterrupt)
            report_outcome(
                report,
                "plan.failed",
                f"{self.title}规划",
                started,
                "interrupted" if interrupted else "failed",
                error,
                error=error,
            )
            if interrupted:
                raise
            return StageResult("failed", error=f"{self.title}规划失败：{error}")

        elapsed = elapsed_ms(started)
        order = " → ".join(call["tool"] for call in plan)
        total = len(plan)
        report(
            "plan.ready",
            f"{self.title}计划已确定（{total} 步，{elapsed} ms）：{order}",
            plan=list(plan),
            total=total,
            duration_ms=elapsed,
        )
        for step, call in enumerate(plan, 1):
            name, args = call["tool"], call["arguments"]
            entry = entries[name]
            progress = f"第 {step}/{total} 步 {name}"
            started = perf_counter()
            details = {"step": step, "total": total, "skill": name}
            report("skill.start", f"{progress} 开始", **details)
            try:
                # 每一步重新读取已提交的证据，只有实际执行成功的观测才提供后续输入。
                inputs = self.resolve_inputs(entry.contract, args, active, active.state)
                observed = entry(active, inputs)
                active.state.commit_observation(
                    active, observed, inputs, contract=entry.contract
                )
            except (Exception, KeyboardInterrupt) as exc:
                error = str(exc) or type(exc).__name__
                trace.append(StageStep(name, args, error=error))
                interrupted = isinstance(exc, KeyboardInterrupt)
                report_outcome(
                    report,
                    "skill.end",
                    progress,
                    started,
                    "interrupted" if interrupted else "failed",
                    error,
                    outputs=[],
                    error=error,
                    **details,
                )
                if interrupted:
                    raise
                return StageResult(
                    "failed", plan, tuple(trace), f"{name} 执行失败：{error}"
                )

            trace.append(StageStep(name, args, observed))
            status = (
                observed.status
                if observed.status in ("success", "unavailable")
                else "failed"
            )
            outputs = list(observed.data) if status == "success" else []
            detail = f"产物：{', '.join(outputs)}" if outputs else observed.summary
            details["error" if status == "failed" else "summary"] = observed.summary
            report_outcome(
                report,
                "skill.end",
                progress,
                started,
                status,
                detail,
                outputs=outputs,
                **details,
            )
            if status == "unavailable":
                return StageResult(status, plan, tuple(trace))
            if status == "failed":
                return StageResult(status, plan, tuple(trace), observed.summary)
        return StageResult("completed", plan, tuple(trace))
