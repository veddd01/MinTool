"""Input selection rules and server lifecycle (real stdio servers, no Docker needed)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from agents import CapabilitySpec, ServerValidatorAgent
from mcp_layer import MCPManager
from mcp_layer.mounts import resolve_input_files


@pytest.mark.parametrize("name", ["", ".", "../secret.txt", "/etc/passwd", "a:b.txt", "a,b.txt"])
def test_resolve_input_files_rejects_unsafe_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        resolve_input_files(tmp_path, [name])


def test_resolve_input_files_requires_existing_regular_file(tmp_path: Path) -> None:
    (tmp_path / "folder").mkdir()
    for name in ("missing.csv", "folder"):
        with pytest.raises(FileNotFoundError):
            resolve_input_files(tmp_path, [name])


def test_resolve_input_files_rejects_symlink_escape(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (tmp_path / "secret.txt").write_text("x", encoding="utf-8")
    try:
        os.symlink(tmp_path / "secret.txt", inputs / "link.txt")
    except OSError:
        pytest.skip("Symlinks are not permitted on this host.")
    with pytest.raises(ValueError, match="escapes"):
        resolve_input_files(inputs, ["link.txt"])


async def test_unregister_latest_server_then_register_again() -> None:
    async with MCPManager() as manager:
        await manager.start_server("calculator", "servers/calculator.py")
        await manager.start_server("text_utils", "servers/text_utils.py")

        with pytest.raises(RuntimeError, match="most recent"):
            await manager.unregister_server("calculator")

        await manager.unregister_server("text_utils")
        assert manager.servers == ["calculator"]
        assert (await manager.call_tool("calculate", {"expression": "6*7"})).ok
        assert not (await manager.call_tool("word_count", {"text": "a"})).ok

        await manager.start_server("text_utils", "servers/text_utils.py")
        assert (await manager.call_tool("word_count", {"text": "a b"})).ok


async def test_failed_start_leaves_existing_servers_working(tmp_path: Path) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("raise SystemExit(1)\n", encoding="utf-8")
    async with MCPManager() as manager:
        await manager.start_server("calculator", "servers/calculator.py")
        with pytest.raises(Exception):
            await manager.start_server("broken", broken)
        with pytest.raises(ValueError, match="already registered"):
            await manager.start_server("calculator", "servers/calculator.py")
        assert manager.servers == ["calculator"]
        assert (await manager.call_tool("calculate", {"expression": "1+1"})).ok


async def test_start_timeout_is_reported_and_manager_stays_usable(tmp_path: Path) -> None:
    hanging = tmp_path / "hanging.py"
    hanging.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    async with MCPManager() as manager:
        await manager.start_server("calculator", "servers/calculator.py")
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(manager.start_server("hanging", hanging), timeout=1)
        assert manager.servers == ["calculator"]
        assert (await manager.call_tool("calculate", {"expression": "1+1"})).ok


class _HostManager(MCPManager):
    """Real stdio processes without Docker, to exercise the validator's lifecycle."""

    async def start_server(self, name, script_path, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.update(isolation="host", input_files=None, output_dir=None)
        return await super().start_server(name, script_path, **kwargs)


async def test_validator_starts_and_closes_a_real_server(tmp_path: Path) -> None:
    code = (
        "from mcp.server.mcpserver import MCPServer\n"
        "mcp = MCPServer('echoes')\n"
        "@mcp.tool()\n"
        "def echo(text: str) -> str:\n"
        "    return text\n"
        "if __name__ == '__main__':\n"
        "    mcp.run(transport='stdio')\n"
    )
    script = tmp_path / "echoes.py"
    script.write_text(code, encoding="utf-8")
    spec = CapabilitySpec(
        server_name="echoes",
        rationale="r",
        tools=[
            {
                "name": "echo",
                "description": "d",
                "smoke_tests": [{"arguments": {"text": "hi"}, "expected_substring": "hi"}],
            }
        ],
    )
    report = await ServerValidatorAgent(manager_factory=_HostManager).validate(spec, script, code)
    assert report.ok, report.errors
