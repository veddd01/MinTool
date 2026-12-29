"""Sandboxed Python code execution via Docker (preferred) or restricted subprocess fallback."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from sandbox.ast_checker import CheckResult, Violation, check_code_ast

BackendName = Literal["docker", "subprocess"]


@dataclass
class ExecutionResult:
    ok: bool
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool
    backend: BackendName | "ast_rejected"
    duration_ms: float
    ast_violations: list[Violation] = field(default_factory=list)


class SandboxRunner(Protocol):
    backend: BackendName

    def run_code(self, code: str, *, timeout: int | None = None) -> ExecutionResult: ...


def docker_available() -> bool:
    """Return True if the Docker CLI is installed and its daemon responds."""
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _sanitize_env(workdir: Path) -> dict[str, str]:
    """Build a minimal environment for subprocess fallback execution."""
    env: dict[str, str] = {
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "HOME": str(workdir),
        "TMP": str(workdir),
        "TEMP": str(workdir),
    }
    if path := os.environ.get("PATH"):
        env["PATH"] = path
    if system_root := os.environ.get("SYSTEMROOT"):
        env["SYSTEMROOT"] = system_root
    return env


def _reject_if_unsafe(code: str, *, block_open: bool = False) -> tuple[CheckResult, ExecutionResult | None]:
    check = check_code_ast(code, block_open=block_open)
    if check.ok:
        return check, None
    return check, ExecutionResult(
        ok=False,
        stdout="",
        stderr=f"AST safety check failed:\n{check.format_errors()}",
        returncode=None,
        timed_out=False,
        backend="ast_rejected",
        duration_ms=0.0,
        ast_violations=check.violations,
    )


class DockerRunner:
    """Run untrusted code inside a locked-down Docker container."""

    backend: BackendName = "docker"

    def __init__(
        self,
        image: str = "mintool-sandbox:latest",
        *,
        timeout_seconds: int = 30,
        memory_limit: str = "512m",
        cpu_limit: float = 1.0,
        block_open: bool = False,
    ) -> None:
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.block_open = block_open

    def run_code(self, code: str, *, timeout: int | None = None) -> ExecutionResult:
        _, rejected = _reject_if_unsafe(code, block_open=self.block_open)
        if rejected is not None:
            return rejected

        effective_timeout = timeout if timeout is not None else self.timeout_seconds
        start = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix="mintool_docker_") as tmpdir:
            script = Path(tmpdir) / "script.py"
            script.write_text(code, encoding="utf-8")

            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                f"--memory={self.memory_limit}",
                f"--cpus={self.cpu_limit}",
                "--read-only",
                "--tmpfs",
                "/tmp:size=64m",
                "-v",
                f"{script}:/workspace/script.py:ro",
                self.image,
                "python",
                "/workspace/script.py",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
                duration_ms = (time.perf_counter() - start) * 1000
                return ExecutionResult(
                    ok=proc.returncode == 0,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    returncode=proc.returncode,
                    timed_out=False,
                    backend="docker",
                    duration_ms=duration_ms,
                )
            except subprocess.TimeoutExpired as exc:
                duration_ms = (time.perf_counter() - start) * 1000
                return ExecutionResult(
                    ok=False,
                    stdout=exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                    stderr=f"Execution timed out after {effective_timeout}s.",
                    returncode=None,
                    timed_out=True,
                    backend="docker",
                    duration_ms=duration_ms,
                )


class SubprocessRunner:
    """Development fallback when Docker is unavailable.

    Enforces AST checks, isolated temp working directory, sanitized env, and timeout.
    Does NOT provide container-level OS isolation.
    """

    backend: BackendName = "subprocess"

    def __init__(
        self,
        *,
        timeout_seconds: int = 30,
        python_executable: str | None = None,
        block_open: bool = False,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.python_executable = python_executable or sys.executable
        self.block_open = block_open

    def run_code(self, code: str, *, timeout: int | None = None) -> ExecutionResult:
        _, rejected = _reject_if_unsafe(code, block_open=self.block_open)
        if rejected is not None:
            return rejected

        effective_timeout = timeout if timeout is not None else self.timeout_seconds
        start = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix="mintool_sub_") as tmpdir:
            workdir = Path(tmpdir)
            script = workdir / "script.py"
            script.write_text(code, encoding="utf-8")

            try:
                proc = subprocess.run(
                    [self.python_executable, "-I", str(script)],
                    cwd=str(workdir),
                    env=_sanitize_env(workdir),
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
                duration_ms = (time.perf_counter() - start) * 1000
                return ExecutionResult(
                    ok=proc.returncode == 0,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    returncode=proc.returncode,
                    timed_out=False,
                    backend="subprocess",
                    duration_ms=duration_ms,
                )
            except subprocess.TimeoutExpired as exc:
                duration_ms = (time.perf_counter() - start) * 1000
                return ExecutionResult(
                    ok=False,
                    stdout=exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                    stderr=f"Execution timed out after {effective_timeout}s.",
                    returncode=None,
                    timed_out=True,
                    backend="subprocess",
                    duration_ms=duration_ms,
                )


def create_runner(
    backend: Literal["auto", "docker", "subprocess"] = "auto",
    *,
    timeout_seconds: int = 30,
    memory_limit: str = "512m",
    cpu_limit: float = 1.0,
    docker_image: str = "mintool-sandbox:latest",
    block_open: bool = False,
) -> DockerRunner | SubprocessRunner:
    """Instantiate the requested sandbox runner, falling back to subprocess in auto mode."""
    if backend == "docker":
        return DockerRunner(
            image=docker_image,
            timeout_seconds=timeout_seconds,
            memory_limit=memory_limit,
            cpu_limit=cpu_limit,
            block_open=block_open,
        )
    if backend == "auto" and docker_available():
        return DockerRunner(
            image=docker_image,
            timeout_seconds=timeout_seconds,
            memory_limit=memory_limit,
            cpu_limit=cpu_limit,
            block_open=block_open,
        )
    return SubprocessRunner(timeout_seconds=timeout_seconds, block_open=block_open)
