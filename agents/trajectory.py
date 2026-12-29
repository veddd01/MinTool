"""Trajectory data structures and JSON/JSONL (+ optional W&B) logger."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from configs.loader import REPO_ROOT, LoggingConfig

_REDACTED = "[REDACTED]"

_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "password",
        "passwd",
        "secret",
        "access_token",
        "auth_token",
        "private_key",
        "credential",
        "credentials",
        "openai_api_key",
        "anthropic_api_key",
        "wandb_api_key",
        "hf_token",
    }
)

_SENSITIVE_KEY_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "_password",
    "_passwd",
    "_secret",
    "_access_token",
    "_auth_token",
    "_private_key",
    "_credential",
    "_credentials",
)

_NON_SECRET_LITERALS: frozenset[str] = frozenset(
    {
        "",
        "none",
        "null",
        "true",
        "false",
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "list",
        "dict",
        "any",
        "object",
        "tuple",
        "set",
        "string",
        "number",
        "integer",
        "boolean",
        "array",
        _REDACTED.lower(),
    }
)

_KEY_CORE = (
    r"(?:[A-Za-z0-9_]*_)?"
    r"(?:api_?key|apikey|secret|password|passwd|access_?token|auth_?token|private_?key|credentials?)"
)

# 1. Quoted structured key/value (e.g. JSON strings: {"api_key": "secret123"}).
_QUOTED_KV_RE = re.compile(
    rf"(?i)(?P<prefix>(?P<kq>['\"]){_KEY_CORE}(?P=kq)\s*[:=]\s*(?P<vq>['\"]))"
    r"(?P<val>(?:\\.|(?!(?P=vq)).)*)"
    r"(?P<suffix>(?P=vq))"
)

# 2. Unquoted key assignment (e.g. DB_PASSWORD=secret123, api_key = "secret123").
#    Skips JSON Schema objects, code calls, type hints, sentinels, and multi-word prose after ':'.
#    Uses a zero-width lookahead for the rest of the line so multiple assignments are processed independently.
_UNQUOTED_KV_RE = re.compile(
    rf"(?i)(?<![A-Za-z0-9_])(?P<prefix>{_KEY_CORE}\s*(?P<op>[:=])\s*)"
    r"(?:(?P<vq>['\"])(?P<qval>(?:\\.|(?!(?P=vq)).)*)(?P=vq)"
    r"|(?P<uval>[^\s'\",}]+)(?=(?P<rest>[^\r\n]*)))"
)


def _is_sensitive_key(key: str) -> bool:
    low = key.lower()
    return low in _SENSITIVE_KEYS or low.endswith(_SENSITIVE_KEY_SUFFIXES)


def _is_safe_literal(value: str) -> bool:
    stripped = value.strip()
    if stripped.lower() in _NON_SECRET_LITERALS:
        return True
    # Preserve code expressions like os.getenv("KEY")
    if "(" in stripped and ")" in stripped:
        return True
    return False


def _replace_quoted_kv(match: re.Match[str]) -> str:
    val = match.group("val")
    if _is_safe_literal(val):
        return match.group(0)
    return f"{match.group('prefix')}{_REDACTED}{match.group('suffix')}"


def _replace_unquoted_kv(match: re.Match[str]) -> str:
    prefix = match.group("prefix")
    vq = match.group("vq")
    if vq is not None:
        val = match.group("qval")
        if _is_safe_literal(val):
            return match.group(0)
        return f"{prefix}{vq}{_REDACTED}{vq}"

    uval = match.group("uval")
    rest = match.group("rest") or ""
    if _is_safe_literal(uval):
        return match.group(0)
    # Preserve code expressions like os.getenv("KEY") even when quotes split uval/rest.
    if "(" in uval and ")" in (uval + rest):
        return match.group(0)
    # Preserve multi-word prose after ':' (e.g. "password: Enter your password").
    if match.group("op") == ":" and re.match(r"^\s+[A-Za-z]", rest):
        return match.group(0)
    return f"{prefix}{_REDACTED}"


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b"), _REDACTED),
    (re.compile(r"\b(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{20,}\b"), _REDACTED),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), _REDACTED),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), _REDACTED),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), _REDACTED),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), _REDACTED),
    (re.compile(r"\bwandb_[A-Za-z0-9_-]{20,}\b"), _REDACTED),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{16,}"), rf"\1{_REDACTED}"),
)


def redact_secrets(value: Any) -> Any:
    """Recursively mask API keys, tokens, and sensitive fields before persisting data."""
    if isinstance(value, str):
        out = value
        for pattern, replacement in _SECRET_PATTERNS:
            out = pattern.sub(replacement, out)
        out = _QUOTED_KV_RE.sub(_replace_quoted_kv, out)
        out = _UNQUOTED_KV_RE.sub(_replace_unquoted_kv, out)
        return out
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str) and _is_sensitive_key(k) and isinstance(v, str):
                result[k] = v if _is_safe_literal(v) else _REDACTED
            else:
                # Recurse into non-string values (e.g. JSON Schema property dicts).
                result[k] = redact_secrets(v)
        return result
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item) for item in value)
    return value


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
        """Write an individual redacted trajectory JSON file and append to trajectories.jsonl."""
        self.trajectory_dir.mkdir(parents=True, exist_ok=True)
        payload = redact_secrets(trajectory.to_dict())

        file_path = self.trajectory_dir / f"{trajectory.run_id}.json"
        file_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        jsonl_path = self.trajectory_dir / "trajectories.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

        if run := self._maybe_init_wandb():
            run.log({"run_id": trajectory.run_id, **payload["metrics"]})

        return file_path
