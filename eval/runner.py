"""Evaluation runner for ToolUseAgent and BuilderOrchestrator task suites."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.orchestrator import BuilderOrchestrator, OrchestratorResult
from agents.tool_user import ToolUseAgent
from agents.trajectory import Trajectory, redact_secrets
from eval.scoring import clear_expected_files, score_task
from sandbox.runner import SandboxUnavailableError
from tasks.schema import EvalTask

RunOne = Callable[[EvalTask], Awaitable[tuple[Trajectory, OrchestratorResult | None]]]


@dataclass
class TaskEvalResult:
    task_id: str
    split: str
    finished: bool  # execution success
    answer_ok: bool | None  # None: the task defines no expected result
    failures: list[str]
    final_answer: str
    error: str | None
    requires_new_server: bool
    predicted_gap: bool | None  # None: no gap detector ran
    build_attempts: int
    registered_server: str | None
    total_calls: int
    successful_calls: int
    invalid_calls: int


@dataclass
class EvalSummary:
    timestamp: str
    total_tasks: int
    completed: int
    errored: int
    execution_success_rate: float | None
    scored_tasks: int
    answer_passed: int
    task_accuracy: float | None
    total_tool_calls: int
    tool_call_success_rate: float | None
    invalid_call_rate: float
    gap_accuracy: float | None
    builder_runs: int
    builder_first_pass_rate: float | None
    builder_eventual_pass_rate: float | None
    run_info: dict[str, Any] = field(default_factory=dict)
    results: list[TaskEvalResult] = field(default_factory=list)


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


async def _evaluate(
    run_one: RunOne,
    tasks: list[EvalTask],
    *,
    workspace_dir: str | Path | None,
    report_path: str | Path | None,
    run_info: dict[str, Any] | None,
) -> EvalSummary:
    workspace = Path(workspace_dir).resolve() if workspace_dir else None
    results: list[TaskEvalResult] = []

    for task in tasks:
        clear_expected_files(task, workspace)
        traj: Trajectory | None = None
        out: OrchestratorResult | None = None
        error: str | None = None
        try:
            traj, out = await run_one(task)
        except SandboxUnavailableError:
            raise  # an infrastructure problem, not a result about the model
        except Exception as exc:
            error = redact_secrets(f"{type(exc).__name__}: {exc}")

        finished = traj is not None and traj.finished
        answer = (traj.final_answer or "") if traj is not None else ""
        failures = score_task(task, answer, workspace) if task.has_expectations else []
        answer_ok = (finished and not failures) if task.has_expectations else None
        calls = traj.tool_calls if traj is not None else []

        results.append(
            TaskEvalResult(
                task_id=task.id,
                split=task.split,
                finished=finished,
                answer_ok=answer_ok,
                failures=failures,
                final_answer=redact_secrets(answer),
                error=error,
                requires_new_server=task.requires_new_server,
                predicted_gap=out.gap_decision.status == "gap_detected" if out else None,
                build_attempts=out.build_attempts if out else 0,
                registered_server=out.registered_server if out else None,
                total_calls=len(calls),
                successful_calls=sum(1 for c in calls if c.ok),
                invalid_calls=sum(1 for c in calls if c.validation_failed),
            )
        )

    scored = [r for r in results if r.answer_ok is not None]
    predicted = [r for r in results if r.predicted_gap is not None]
    built = [r for r in predicted if r.predicted_gap]
    total_calls = sum(r.total_calls for r in results)
    summary = EvalSummary(
        timestamp=datetime.now(timezone.utc).isoformat(),
        total_tasks=len(results),
        completed=sum(r.finished for r in results),
        errored=sum(r.error is not None for r in results),
        execution_success_rate=_rate(sum(r.finished for r in results), len(results)),
        scored_tasks=len(scored),
        answer_passed=sum(bool(r.answer_ok) for r in scored),
        task_accuracy=_rate(sum(bool(r.answer_ok) for r in scored), len(scored)),
        total_tool_calls=total_calls,
        tool_call_success_rate=_rate(sum(r.successful_calls for r in results), total_calls),
        invalid_call_rate=_rate(sum(r.invalid_calls for r in results), total_calls) or 0.0,
        gap_accuracy=_rate(sum(r.predicted_gap == r.requires_new_server for r in predicted), len(predicted)),
        builder_runs=len(built),
        builder_first_pass_rate=_rate(
            sum(r.registered_server is not None and r.build_attempts == 1 for r in built), len(built)
        ),
        builder_eventual_pass_rate=_rate(sum(r.registered_server is not None for r in built), len(built)),
        run_info=run_info or {},
        results=results,
    )

    if report_path is not None:
        dest = Path(report_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(asdict(summary), indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


async def evaluate_tasks(
    orchestrator: BuilderOrchestrator,
    tasks: list[EvalTask],
    *,
    workspace_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    run_info: dict[str, Any] | None = None,
) -> EvalSummary:
    """Evaluate the builder pipeline (discover, build, execute) across tasks."""

    async def run_one(task: EvalTask) -> tuple[Trajectory, OrchestratorResult]:
        out = await orchestrator.run(
            task.prompt,
            metadata={"task_id": task.id, "split": task.split},
            input_files=task.input_files,
        )
        return out.trajectory, out

    return await _evaluate(
        run_one, tasks, workspace_dir=workspace_dir, report_path=report_path, run_info=run_info
    )


async def evaluate_agent(
    agent: ToolUseAgent,
    tasks: list[EvalTask],
    *,
    workspace_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    run_info: dict[str, Any] | None = None,
) -> EvalSummary:
    """Evaluate a plain tool-use agent (no builder) across tasks."""

    async def run_one(task: EvalTask) -> tuple[Trajectory, None]:
        return await agent.run(task.prompt, metadata={"task_id": task.id, "split": task.split}), None

    return await _evaluate(
        run_one, tasks, workspace_dir=workspace_dir, report_path=report_path, run_info=run_info
    )


def format_summary(summary: EvalSummary) -> str:
    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    lines = []
    for r in summary.results:
        status = "ERROR" if r.error else {True: "PASS", False: "FAIL", None: "UNSCORED"}[r.answer_ok]
        detail = r.error or "; ".join(r.failures)
        lines.append(f"[{r.task_id}] {status:8} finished={r.finished!s:5} calls={r.total_calls:2d} {detail}".rstrip())
    lines += [
        "",
        f"Execution success:        {pct(summary.execution_success_rate)} ({summary.completed}/{summary.total_tasks})",
        f"Task accuracy:            {pct(summary.task_accuracy)} ({summary.answer_passed}/{summary.scored_tasks} scored)",
        f"Tool-call success:        {pct(summary.tool_call_success_rate)} of {summary.total_tool_calls}",
        f"Builder first-pass:       {pct(summary.builder_first_pass_rate)} of {summary.builder_runs} builds",
        f"Builder eventual success: {pct(summary.builder_eventual_pass_rate)}",
    ]
    return "\n".join(lines)
