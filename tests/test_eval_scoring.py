"""Scoring rules, report metrics, and a check that expected answers match the fixtures."""

from __future__ import annotations

import csv
import hashlib
import statistics
from pathlib import Path
from typing import Any

import pytest

from agents import LLMResponse, ToolUseAgent
from configs.loader import REPO_ROOT
from eval.runner import evaluate_agent
from eval.scoring import check_text
from tasks.fixtures import seed_workspace
from tasks.schema import EvalTask, ExpectedNumber, load_tasks


class _NoTools:
    def get_openai_tools(self) -> list[dict[str, Any]]:
        return []


class _Replies:
    model = "fake"

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)

    async def chat(self, messages: Any, *, tools: Any = None) -> LLMResponse:
        if not self.replies:
            raise RuntimeError("endpoint down")
        return LLMResponse(content=self.replies.pop(0))


def test_numbers_match_whole_values_only() -> None:
    assert check_text("total 120", ["12"], []) == ["missing number 12"]
    assert check_text("It is $1,159.20.", [], [ExpectedNumber(value=1159.2)]) == []
    assert check_text("Sum: 12,500", ["12500"], []) == []
    assert check_text("helloworldexample", ["helloWorldExample"], [], case_sensitive=True)


async def test_finished_is_not_correct(tmp_path: Path) -> None:
    tasks = [
        EvalTask(id="wrong", prompt="p", expected_substrings=["42"]),
        EvalTask(id="unscored", prompt="p"),
        EvalTask(id="error", prompt="p", expected_substrings=["42"]),
    ]
    agent = ToolUseAgent(_Replies(["41", "anything"]), _NoTools())  # type: ignore[arg-type]
    summary = await evaluate_agent(agent, tasks)

    assert [r.answer_ok for r in summary.results] == [False, None, False]
    assert (summary.completed, summary.errored, summary.scored_tasks, summary.answer_passed) == (2, 1, 2, 0)
    assert summary.task_accuracy == 0.0
    assert summary.tool_call_success_rate is None and summary.builder_first_pass_rate is None


async def test_stale_output_file_cannot_pass(tmp_path: Path) -> None:
    (tmp_path / "report.txt").write_text("1990", encoding="utf-8")
    task = EvalTask(id="f", prompt="p", expected_files={"report.txt": {"numbers": [{"value": 1990}]}})
    agent = ToolUseAgent(_Replies(["saved"]), _NoTools())  # type: ignore[arg-type]
    summary = await evaluate_agent(agent, [task], workspace_dir=tmp_path)
    assert summary.results[0].answer_ok is False
    assert summary.results[0].failures == ["file 'report.txt' was not created"]


def test_expected_answers_match_fixtures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from servers import calculator, sqlite_tools, text_utils

    root = seed_workspace(tmp_path)
    monkeypatch.setenv("SANDBOX_DIR", str(root))
    suites = [load_tasks(REPO_ROOT / "tasks" / n) for n in ("handwritten_week1.json", "builder_week2.json")]
    tasks = {t.id: t for suite in suites for t in suite}
    assert all(t.has_expectations and t.split == "eval" for t in tasks.values())

    def numbers(task_id: str) -> list[float]:
        return [n.value for n in tasks[task_id].expected_numbers]

    rows = list(csv.DictReader((root / "sales.csv").open(encoding="utf-8")))
    revenue = [float(r["revenue"]) for r in rows]
    units = [float(r["units"]) for r in rows]
    by_region: dict[str, float] = {}
    for row in rows:
        by_region[row["region"]] = by_region.get(row["region"], 0) + float(row["revenue"])
    top = max(by_region, key=by_region.__getitem__)
    words = text_utils.word_count((root / "notes.txt").read_text(encoding="utf-8"))

    assert numbers("w1-01") == [
        calculator.calculate("sqrt(144) + 3.5 * 8")["result"],
        pytest.approx(calculator.convert_units(10, "mi", "km")["result"]),
    ]
    assert numbers("w1-02") == [pytest.approx(calculator.convert_units(98.6, "f", "c")["result"])]
    assert numbers("w1-03") == [words["words"], words["unique_words"]]
    assert numbers("w1-06") == [pytest.approx(statistics.mean(revenue)), max(revenue)]
    assert tasks["w1-07"].expected_substrings == [top] and numbers("w1-07") == [by_region[top]]
    gadget = sum(float(r["revenue"]) for r in rows if r["product"] == "Gadget")
    assert numbers("w1-08") == [pytest.approx(gadget * 0.92)]
    low = sqlite_tools.run_query("inventory.db", "SELECT name FROM items WHERE stock < 40")["rows"]
    assert tasks["w1-09"].expected_substrings == [r["name"] for r in low]
    totals = sqlite_tools.run_query(
        "inventory.db", "SELECT SUM(stock * unit_price) AS v FROM items GROUP BY category"
    )["rows"]
    wanted = [n.value for n in tasks["w1-10"].expected_files["report.txt"].numbers]
    assert sorted(wanted) == sorted(r["v"] for r in totals)
    assert tasks["b2-02"].expected_substrings == [hashlib.sha256(b"mintool").hexdigest()]
    assert numbers("b2-03") == [pytest.approx(statistics.correlation(units, revenue))]
    assert numbers("b2-04") == [17 * 23]
