"""Deterministic answer checks. Finishing a trajectory is never treated as being correct."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from tasks.schema import EvalTask, ExpectedNumber

_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
_PLAIN_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def check_text(
    text: str,
    substrings: Sequence[str],
    numbers: Sequence[ExpectedNumber],
    *,
    case_sensitive: bool = False,
) -> list[str]:
    """Return one message per unmet expectation (empty list means all were met).

    Numeric expectations match whole numbers only, so "12" does not match "120".
    """
    cleaned = _THOUSANDS_RE.sub("", text)
    haystack = cleaned if case_sensitive else cleaned.lower()
    found = [float(match) for match in _NUMBER_RE.findall(cleaned)]
    wanted_numbers = list(numbers)

    failures: list[str] = []
    for sub in substrings:
        if _PLAIN_NUMBER_RE.fullmatch(sub):
            wanted_numbers.append(ExpectedNumber(value=float(sub)))
        elif (sub if case_sensitive else sub.lower()) not in haystack:
            failures.append(f"missing text {sub!r}")
    for want in wanted_numbers:
        if not any(abs(got - want.value) <= want.tolerance for got in found):
            failures.append(f"missing number {want.value:g}")
    return failures


def _workspace_file(workspace_dir: Path, name: str) -> Path:
    root = workspace_dir.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Expected file must be inside the workspace: {name!r}")
    return path


def clear_expected_files(task: EvalTask, workspace_dir: Path | None) -> None:
    """Delete expected outputs before a run so a stale file cannot pass the check."""
    if not task.expected_files:
        return
    if workspace_dir is None:
        raise ValueError(f"Task {task.id} checks files, so workspace_dir is required.")
    for name in task.expected_files:
        _workspace_file(workspace_dir, name).unlink(missing_ok=True)


def score_task(task: EvalTask, answer: str, workspace_dir: Path | None) -> list[str]:
    failures = check_text(
        answer, task.expected_substrings, task.expected_numbers, case_sensitive=task.case_sensitive
    )
    for name, expected in task.expected_files.items():
        assert workspace_dir is not None  # enforced by clear_expected_files
        path = _workspace_file(workspace_dir, name)
        if not path.is_file():
            failures.append(f"file {name!r} was not created")
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        failures.extend(
            f"file {name!r}: {message}"
            for message in check_text(
                content, expected.substrings, expected.numbers, case_sensitive=task.case_sensitive
            )
        )
    return failures
