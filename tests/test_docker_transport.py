"""Unit tests for hardened Docker stdio MCP transport and manager isolation enforcement."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mcp_layer import MCPManager, build_docker_mcp_command, open_docker_mcp_session, remove_container
from mcp_layer.mounts import resolve_input_files
from sandbox import SandboxUnavailableError


def test_build_docker_mcp_command_hardens_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcp_layer.docker_transport.docker_available", lambda: True)
    script = tmp_path / "gen_server.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    name, cmd, args = build_docker_mcp_command(script, image="mintool-sandbox:test")
    assert name.startswith("mintool-mcp-")
    assert cmd == "docker"
    assert args[:3] == ["run", "-i", "--rm"]
    assert "-t" not in args
    assert "--tty" not in args
    assert "-it" not in args
    assert {
        f"--name={name}",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--ulimit=nofile=256:256",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=1.0",
        "--network=none",
        "--read-only",
        "/tmp:size=64m,noexec,nosuid,nodev",
        "HOME=/tmp",
        f"{script.resolve()}:/workspace/server.py:ro",
    }.issubset(set(args))
    assert "SANDBOX_DIR=/workspace/data" not in args


def test_build_docker_mcp_command_mounts_only_selected_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcp_layer.docker_transport.docker_available", lambda: True)
    script = tmp_path / "gen_server.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "sales.csv").write_text("a,b\n", encoding="utf-8")
    (inputs / "secret.txt").write_text("no\n", encoding="utf-8")
    out = tmp_path / "out"

    selected = resolve_input_files(inputs, ["sales.csv"])
    _, _, args = build_docker_mcp_command(script, input_files=selected, output_dir=out)

    mounts = [args[i + 1] for i, arg in enumerate(args) if arg == "-v"]
    assert mounts == [
        f"{script.resolve()}:/workspace/server.py:ro",
        f"{(inputs / 'sales.csv').resolve()}:/workspace/inputs/sales.csv:ro",
        f"{out.resolve()}:/workspace/outputs:rw",
    ]
    assert not any("secret.txt" in arg for arg in args)


def test_build_docker_mcp_command_fails_closed_without_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcp_layer.docker_transport.docker_available", lambda: False)
    script = tmp_path / "gen_server.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    with pytest.raises(SandboxUnavailableError):
        build_docker_mcp_command(script)


def test_remove_container_uses_timeout_and_swallows_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], int | None]] = []

    def fake_run(cmd, **kwargs):
        seen.append((cmd, kwargs.get("timeout")))
        raise subprocess.TimeoutExpired(cmd, 10)

    monkeypatch.setattr("mcp_layer.docker_transport.subprocess.run", fake_run)
    remove_container("mintool-mcp-test", timeout=7)
    assert seen == [(["docker", "rm", "-f", "mintool-mcp-test"], 7)]


async def test_register_generated_server_requires_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcp_layer.docker_transport.docker_available", lambda: False)
    script = tmp_path / "gen_server.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    async with MCPManager() as manager:
        with pytest.raises(SandboxUnavailableError):
            await manager.register_generated_server("gen_tool", script)


async def test_start_server_rejects_unknown_isolation(tmp_path: Path) -> None:
    script = tmp_path / "s.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    async with MCPManager() as manager:
        with pytest.raises(ValueError, match="Unknown isolation mode"):
            await manager.start_server("s", script, isolation="vm")  # type: ignore[arg-type]


async def test_open_docker_mcp_session_cleans_up_on_teardown_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import asynccontextmanager

    script = tmp_path / "s.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    removed: list[str] = []

    monkeypatch.setattr("mcp_layer.docker_transport.docker_available", lambda: True)
    monkeypatch.setattr("mcp_layer.docker_transport.remove_container", lambda name, **kw: removed.append(name))

    @asynccontextmanager
    async def fake_stdio_client(params):
        try:
            yield (object(), object())
        finally:
            raise RuntimeError("stdio teardown exploded")

    class FakeSession:
        def __init__(self, r, w) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def initialize(self) -> None:
            return None

    monkeypatch.setattr("mcp_layer.docker_transport.stdio_client", fake_stdio_client)
    monkeypatch.setattr("mcp_layer.docker_transport.ClientSession", FakeSession)

    with pytest.raises(RuntimeError, match="stdio teardown exploded"):
        async with open_docker_mcp_session(script) as (cname, _session):
            assert cname.startswith("mintool-mcp-")

    assert len(removed) == 1
    assert removed[0].startswith("mintool-mcp-")


async def test_manager_close_cleans_up_container_on_aclose_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    removed: list[str] = []
    monkeypatch.setattr("mcp_layer.manager.remove_container", lambda name, **kw: removed.append(name))

    manager = MCPManager()
    manager._containers["gen"] = "mintool-mcp-leakcheck"

    async def failing_aclose() -> None:
        raise RuntimeError("exit stack close failed")

    manager._exit_stack.aclose = failing_aclose  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="exit stack close failed"):
        await manager.close()

    assert removed == ["mintool-mcp-leakcheck"]
