"""Unit tests for AST safety checker and sandbox runner."""

from __future__ import annotations

import pytest

from sandbox import SubprocessRunner, check_code_ast, create_runner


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
    assert check_code_ast(code, block_open=False).ok
    assert not check_code_ast(code, block_open=True).ok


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
