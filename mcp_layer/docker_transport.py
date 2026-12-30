"""Hardened Docker stdio transport helpers for running untrusted MCP servers in isolation."""

from __future__ import annotations

import subprocess
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

from mcp_layer.mounts import CONTAINER_INPUT_DIR, CONTAINER_OUTPUT_DIR, prepare_output_dir
from sandbox.runner import SandboxUnavailableError, docker_available


def build_docker_mcp_command(
    script_path: str | Path,
    *,
    image: str = "mintool-sandbox:latest",
    memory_limit: str = "512m",
    cpu_limit: float = 1.0,
    pids_limit: int = 64,
    nofile_limit: int = 256,
    input_files: Mapping[str, Path] | None = None,
    output_dir: str | Path | None = None,
    server_args: list[str] | None = None,
    container_name: str | None = None,
) -> tuple[str, str, list[str]]:
    """Build a hardened ``docker run -i`` command for a stdio MCP server.

    Returns ``(container_name, command, args)`` suitable for ``StdioServerParameters``.
    Raises ``FileNotFoundError`` if ``script_path`` does not exist and
    ``SandboxUnavailableError`` if Docker is unavailable.
    """
    if not docker_available():
        raise SandboxUnavailableError(
            "Docker is required to run generated MCP servers in isolation. "
            "Install and start Docker to register generated servers."
        )

    resolved_script = Path(script_path).resolve()
    if not resolved_script.is_file():
        raise FileNotFoundError(f"MCP server script not found: {resolved_script}")

    name = container_name or f"mintool-mcp-{uuid.uuid4().hex}"
    args: list[str] = [
        "run",
        "-i",
        "--rm",
        f"--name={name}",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--pids-limit={pids_limit}",
        f"--ulimit=nofile={nofile_limit}:{nofile_limit}",
        f"--memory={memory_limit}",
        f"--memory-swap={memory_limit}",
        f"--cpus={cpu_limit}",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:size=64m,noexec,nosuid,nodev",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{resolved_script}:/workspace/server.py:ro",
    ]

    # ``input_files`` comes from mounts.resolve_input_files: {relative name: host file}.
    for rel_name, host_path in (input_files or {}).items():
        args.extend(["-v", f"{host_path}:{CONTAINER_INPUT_DIR}/{rel_name}:ro"])

    if output_dir is not None:
        args.extend(["-v", f"{prepare_output_dir(output_dir)}:{CONTAINER_OUTPUT_DIR}:rw"])

    args.extend([image, "python", "/workspace/server.py", *(server_args or [])])
    return name, "docker", args


def remove_container(container_name: str, *, timeout: int = 10) -> None:
    """Force-remove a Docker container with a bounded timeout; never raises on cleanup failure."""
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


@asynccontextmanager
async def open_docker_mcp_session(
    script_path: str | Path,
    *,
    image: str = "mintool-sandbox:latest",
    memory_limit: str = "512m",
    cpu_limit: float = 1.0,
    pids_limit: int = 64,
    nofile_limit: int = 256,
    input_files: Mapping[str, Path] | None = None,
    output_dir: str | Path | None = None,
    server_args: list[str] | None = None,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
    cleanup_timeout: int = 10,
) -> AsyncIterator[tuple[str, ClientSession]]:
    """Own the full Docker stdio MCP server lifecycle without a TTY or host fallback.

    Always force-removes the container on exit, even if initialization or teardown raises.
    """
    container_name, cmd, cmd_args = build_docker_mcp_command(
        script_path,
        image=image,
        memory_limit=memory_limit,
        cpu_limit=cpu_limit,
        pids_limit=pids_limit,
        nofile_limit=nofile_limit,
        input_files=input_files,
        output_dir=output_dir,
        server_args=server_args,
    )
    server_env = get_default_environment()
    if env:
        server_env.update(env)

    params = StdioServerParameters(
        command=cmd,
        args=cmd_args,
        env=server_env,
        cwd=str(cwd) if cwd is not None else None,
    )

    stack = AsyncExitStack()
    try:
        read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        yield container_name, session
    finally:
        try:
            await stack.aclose()
        finally:
            remove_container(container_name, timeout=cleanup_timeout)
