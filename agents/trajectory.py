"""Trajectory data structures and JSON/JSONL (+ optional W&B) logger."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from configs.loader import REPO_ROOT, LoggingConfig


@dataclass
class ToolCallRecord:
    turn: int
    call_id: str
    tool_name: str
    server_name: str | None
    arguments: dict[str, Any] | None
    raw_arguments: str
    ok: bool
    validation_failed: bool
    output: str
    error: str | None
    latency_ms: float


@dataclass
class Trajectory:
    task: str
    model: str
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    final_answer: str | None = None
    turns: int = 0
    finished: bool = False
    stopped_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def metrics(self) -> dict[str, Any]:
        total_calls = len(self.tool_calls)
        failed_calls = sum(1 for c in self.tool_calls if not c.ok)
        invalid_calls = sum(1 for c in self.tool_calls if c.validation_failed)
        return {
            "turns": self.turns,
            "total_calls": total_calls,
            "failed_calls": failed_calls,
            "invalid_calls": invalid_calls,
            "invalid_call_rate": (invalid_calls / total_calls) if total_calls else 0.0,
            "finished": self.finished,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["metrics"] = self.metrics()
        return data


class TrajectoryLogger:
    """Persists agent trajectories to JSON/JSONL and optionally logs summary metrics to W&B."""

    def __init__(
        self,
        trajectory_dir: str | Path = "outputs/trajectories",
        logging_config: LoggingConfig | None = None,
    ) -> None:
        base = Path(trajectory_dir)
        self.trajectory_dir = base if base.is_absolute() else (REPO_ROOT / base)
        self.logging_config = logging_config or LoggingConfig()
        self._wandb_run: Any = None

    def _maybe_init_wandb(self) -> Any:
        if self.logging_config.backend != "wandb":
            return None
        if not os.getenv("WANDB_API_KEY"):
            return None
        if self._wandb_run is None:
            try:
                import wandb

                self._wandb_run = wandb.init(
                    project=self.logging_config.project,
                    reinit=True,
                )
            except Exception:
                return None
        return self._wandb_run

    def save(self, trajectory: Trajectory) -> Path:
        """Write an individual trajectory JSON file and append a line to trajectories.jsonl."""
        self.trajectory_dir.mkdir(parents=True, exist_ok=True)
        payload = trajectory.to_dict()

        file_path = self.trajectory_dir / f"{trajectory.run_id}.json"
        file_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        jsonl_path = self.trajectory_dir / "trajectories.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

        if run := self._maybe_init_wandb():
            run.log({"run_id": trajectory.run_id, **payload["metrics"]})

        return file_path
