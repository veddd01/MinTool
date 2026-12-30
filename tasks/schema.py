"""Structured task schema and split loader for Week 2+ evaluation and RL datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ExpectedNumber(BaseModel):
    value: float
    tolerance: float = 1e-6


class FileExpectation(BaseModel):
    """Checks on a file the task must create (relative to the sandbox workspace)."""

    substrings: list[str] = Field(default_factory=list)
    numbers: list[ExpectedNumber] = Field(default_factory=list)


class EvalTask(BaseModel):
    id: str
    prompt: str
    split: Literal["dev", "eval"] = "dev"
    requires_new_server: bool = False
    servers: list[str] = Field(default_factory=list)
    expected_substrings: list[str] = Field(default_factory=list)
    expected_numbers: list[ExpectedNumber] = Field(default_factory=list)
    case_sensitive: bool = False
    expected_files: dict[str, FileExpectation] = Field(default_factory=dict)
    input_files: list[str] = Field(default_factory=list)

    @property
    def has_expectations(self) -> bool:
        return bool(self.expected_substrings or self.expected_numbers or self.expected_files)


def load_tasks(path: str | Path, *, split: Literal["dev", "eval"] | None = None) -> list[EvalTask]:
    """Load and validate structured tasks from a JSON file, optionally filtered by split."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = [EvalTask.model_validate(item) for item in raw]
    if split is not None:
        return [t for t in tasks if t.split == split]
    return tasks
