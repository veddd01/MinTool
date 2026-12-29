"""Unit tests for AST safety checker and sandbox runner."""

from __future__ import annotations

import subprocess

import pytest

from sandbox import (
    DockerRunner,
    SandboxUnavailableError,
    SubprocessRunner,
    check_code_ast,
    create_runner,
)


def test_ast_allows_safe_code() -> None:
    code = (
        "import math\n"
        "values = [1, 2, 3, 4]\n"
        "print(round(math.sqrt(sum(values)), 3))\n"
    )
    result = check_code_ast(code)
    assert result.ok
    assert result.violations == []


@pytest.mark.parametrize(
    "snippet",
    [
        "import os\nos.system('echo hi')",
        "from os import system\nsystem('echo hi')",
        "import os as o\no.popen('ls')",
        "import subprocess\nsubprocess.run(['ls'])",
        "import socket",
        "import urllib.request",
        "import requests",
        "eval('1 + 1')",
        "exec('x = 1')",
        "compile('1', '<x>', 'eval')",
        "__import__('os')",
        "x = ().__class__.__bases__",
    ],
)
def test_ast_blocks_unsafe_code(snippet: str) -> None:
    result = check_code_ast(snippet)
    assert not result.ok
    assert result.violations


def test_ast_reports_syntax_error() -> None:
    result = check_code_ast("def broken(:\n    pass")
    assert not result.ok
    assert result.violations[0].kind == "syntax_error"


def test_ast_block_open_option() -> None:
    code = "open('secret.txt', 'r').read()"
    assert not check_code_ast(code).ok
    assert check_code_ast(code, block_open=False).ok
    assert not check_code_ast(code, block_open=True).ok


@pytest.mark.parametrize(
    "snippet",
    [
        "from pathlib import Path\nprint(Path('/etc/passwd').read_text())",
        "from pathlib import Path\np = Path('x.txt')\np.write_text('hi')",
        "from pathlib import Path\np = Path('x.txt')\np.read_bytes()",
        "from pathlib import Path\np = Path('x.txt')\np.open('r')",
        "import io\nio.open('x.txt')",
        "from pathlib import Path\np = Path('x.txt')\np.unlink()",
        "from pathlib import Path\nPath('d').rmdir()",
        "f = open\nf('/etc/passwd')",
        "import io\nfn = io.open\nfn('/etc/passwd')",
        "from codecs import open as c\nc('/etc/passwd')",
        "from pathlib import Path\ngetattr(Path('/etc/passwd'), 'read_text')()",
        "from pathlib import Path\nprint(list(Path('/').iterdir()))",
        "import sys\nsys.modules['os']",
    ],
)
def test_ast_blocks_file_io_and_pathlib_by_default(snippet: str) -> None:
    result = check_code_ast(snippet)
    assert not result.ok
    assert result.violations


def test_ast_two_pass_alias_resolution() -> None:
    code = "def f():\n    return c('/etc/passwd')\nfrom codecs import open as c\n"
    result = check_code_ast(code)
    assert not result.ok
    assert result.violations


def test_subprocess_runner_executes_safe_code() -> None:
    runner = SubprocessRunner(timeout_seconds=10)
    res = runner.run_code("print(2 + 40)")
    assert res.ok
    assert res.backend == "subprocess"
    assert res.stdout.strip() == "42"
    assert not res.timed_out


def test_subprocess_runner_rejects_unsafe_code_before_execution() -> None:
    runner = SubprocessRunner(timeout_seconds=10)
    res = runner.run_code("import subprocess\nsubprocess.run(['echo', 'bad'])")
    assert not res.ok
    assert res.backend == "ast_rejected"
    assert res.ast_violations


def test_subprocess_runner_enforces_timeout() -> None:
    runner = SubprocessRunner(timeout_seconds=1)
    res = runner.run_code("import time\ntime.sleep(5)")
    assert not res.ok
    assert res.timed_out


def test_create_runner_subprocess_explicit() -> None:
    runner = create_runner("subprocess", timeout_seconds=5)
    assert runner.backend == "subprocess"


def test_auto_backend_never_falls_back_to_subprocess(monkeypatch) -> None:
    monkeypatch.setattr("sandbox.runner.docker_available", lambda: False)
    with pytest.raises(SandboxUnavailableError):
        create_runner("auto")


def test_docker_runner_hardens_and_removes_timed_out_container(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("sandbox.runner.subprocess.run", fake_run)
    res = DockerRunner(timeout_seconds=1).run_code("print(1)")
    assert res.timed_out
    assert {"--cap-drop=ALL", "--pids-limit=64", "--network=none"} <= set(calls[0])
    name = next(a for a in calls[0] if a.startswith("--name=")).split("=", 1)[1]
    assert calls[1] == ["docker", "rm", "-f", name]


def test_docker_runner_cleanup_error_does_not_mask_timeout(monkeypatch) -> None:
    def fake_run(cmd, **kwargs):
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, 1)
        raise subprocess.TimeoutExpired(cmd, 10)

    monkeypatch.setattr("sandbox.runner.subprocess.run", fake_run)
    res = DockerRunner(timeout_seconds=1).run_code("print(1)")
    assert res.timed_out
    assert not res.ok


def test_create_runner_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unknown sandbox backend"):
        create_runner("dockr")  # type: ignore[arg-type]
