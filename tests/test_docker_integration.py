"""Real Docker integration tests for DockerRunner and containerized MCP execution.

Excluded from default pytest runs; invoke on a host with Docker installed via:
    python -m pytest -m docker -v
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mcp_layer import MCPManager
from mcp_layer.mounts import resolve_input_files
from sandbox import DockerRunner, docker_available

pytestmark = pytest.mark.docker


def _require_docker() -> None:
    if not docker_available():
        pytest.skip("Docker daemon is not available on this host.")


def test_docker_runner_executes_safe_code() -> None:
    _require_docker()
    res = DockerRunner(timeout_seconds=15).run_code("print(2 + 40)")
    assert res.ok, res.stderr
    assert res.backend == "docker"
    assert res.stdout.strip() == "42"


def test_docker_runner_enforces_network_and_readonly_fs() -> None:
    _require_docker()
    # Read-only root FS must reject writes outside /tmp.
    res = DockerRunner(timeout_seconds=15, block_open=False).run_code(
        "open('/workspace/should_fail.txt', 'w').write('x')"
    )
    assert not res.ok


def test_docker_runner_blocks_outbound_network() -> None:
    _require_docker()
    proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "mintool-sandbox:latest",
            "python",
            "-c",
            "import socket; socket.create_connection(('1.1.1.1', 53), timeout=2)",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode != 0


async def test_docker_mcp_server_register_call_and_cleanup(tmp_path: Path) -> None:
    _require_docker()
    script = tmp_path / "echo_server.py"
    script.write_text(
        "from mcp.server.mcpserver import MCPServer\n"
        "mcp = MCPServer('echo_docker')\n"
        "@mcp.tool()\n"
        "def echo(text: str) -> str:\n"
        "    return f'docker:{text}'\n"
        "if __name__ == '__main__':\n"
        "    mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )
    script.chmod(0o644)

    async with MCPManager() as manager:
        await manager.register_generated_server("echo_docker", script)
        res = await manager.call_tool("echo", {"text": "ok"})
        assert res.ok, res.error
        assert "docker:ok" in res.content

    ps = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=mintool-mcp-", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert ps.stdout.strip() == "", f"Leaked MCP containers: {ps.stdout}"


def test_docker_runner_timeout_cleans_up_container() -> None:
    _require_docker()
    res = DockerRunner(timeout_seconds=2).run_code("import time\ntime.sleep(30)")
    assert not res.ok
    assert res.timed_out

    ps = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=mintool-", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert ps.stdout.strip() == "", f"Leaked containers: {ps.stdout}"


_PROBE_SERVER = """
from pathlib import Path
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("probe")

@mcp.tool()
def read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")

@mcp.tool()
def write(path: str, text: str) -> str:
    Path(path).write_text(text, encoding="utf-8")
    return "written"

if __name__ == "__main__":
    mcp.run(transport="stdio")
"""


async def test_docker_scoped_inputs_and_outputs(tmp_path: Path) -> None:
    _require_docker()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("allowed.txt", "secret.txt"):
        (inputs / name).write_text(name, encoding="utf-8")
        (inputs / name).chmod(0o644)
    script = tmp_path / "probe.py"
    script.write_text(_PROBE_SERVER, encoding="utf-8")
    script.chmod(0o644)
    out = tmp_path / "out"

    async with MCPManager() as manager:
        await manager.register_generated_server(
            "probe",
            script,
            input_files=resolve_input_files(inputs, ["allowed.txt"]),
            output_dir=out,
        )
        read = await manager.call_tool("read", {"path": "/workspace/inputs/allowed.txt"})
        assert read.ok and "allowed.txt" in read.content, read.error

        overwrite = await manager.call_tool("write", {"path": "/workspace/inputs/allowed.txt", "text": "x"})
        assert not overwrite.ok
        new_input = await manager.call_tool("write", {"path": "/workspace/inputs/new.txt", "text": "x"})
        assert not new_input.ok

        for unauthorized in ("/workspace/inputs/secret.txt", str(inputs / "secret.txt")):
            res = await manager.call_tool("read", {"path": unauthorized})
            assert not res.ok, res.content

        written = await manager.call_tool("write", {"path": "/workspace/outputs/result.txt", "text": "done"})
        assert written.ok, written.error

    assert (inputs / "allowed.txt").read_text(encoding="utf-8") == "allowed.txt"
    assert (out / "result.txt").read_text(encoding="utf-8") == "done"
