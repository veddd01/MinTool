"""Shared sandbox directory confinement helper for file-backed MCP servers."""

from __future__ import annotations

import os
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "sandbox_workspace"


MAX_FILE_BYTES = 10 * 1024 * 1024


def check_size(size: int) -> None:
    if size > MAX_FILE_BYTES:
        raise ValueError(f"File is {size} bytes; the limit is {MAX_FILE_BYTES}.")


def get_sandbox_root() -> Path:
    """Return the resolved sandbox workspace directory, creating it if needed."""
    env_dir = os.getenv("SANDBOX_DIR")
    root = Path(env_dir).resolve() if env_dir else _DEFAULT_ROOT.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_sandbox_path(rel_path: str, *, must_exist: bool = False) -> Path:
    """Resolve a relative path strictly inside the sandbox root.

    Raises ValueError if the path escapes the sandbox directory or is absolute
    outside the sandbox.
    """
    if "\x00" in rel_path:
        raise ValueError("Path must not contain null bytes.")

    root = get_sandbox_root()
    raw = Path(rel_path)
    if raw.is_absolute():
        raise ValueError("Absolute paths are not allowed; use a path relative to the sandbox directory.")

    candidate = (root / raw).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Path '{rel_path}' escapes the sandbox directory.")

    if must_exist and not candidate.exists():
        raise FileNotFoundError(f"Path not found in sandbox: '{rel_path}'")

    return candidate
