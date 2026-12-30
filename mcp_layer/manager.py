"""Runtime MCP server manager: starts stdio servers, merges tools, validates args, and routes calls."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

from configs.loader import REPO_ROOT, MCPServerConfig
from mcp_layer.docker_transport import open_docker_mcp_session, remove_container
from mcp_layer.schema import extract_input_schema, mcp_tool_to_openai, validate_arguments

IsolationMode = Literal["host", "docker"]


@dataclass
class RegisteredTool:
    public_name: str
    server_name: str
    remote_name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolCallResult:
    ok: bool
    tool_name: str
    server_name: str | None
    content: str
    structured_content: Any = None
    error: str | None = None
    validation_failed: bool = False
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _format_mcp_content(result: Any) -> tuple[str, Any]:
    structured = getattr(result, "structured_content", None)
    blocks = getattr(result, "content", None) or []
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
        else:
            parts.append(str(block))
    text_out = "\n".join(parts).strip()
    if not text_out and structured is not None:
        text_out = json.dumps(structured, ensure_ascii=False)
    return text_out, structured


class MCPManager:
    """Manages multiple MCP stdio server sessions and routes validated tool calls."""

    def __init__(
        self,
        *,
        sandbox_dir: str | Path | None = None,
        python_executable: str | None = None,
        repo_root: Path = REPO_ROOT,
        docker_image: str = "mintool-sandbox:latest",
    ) -> None:
        self.repo_root = repo_root
        self.sandbox_dir = Path(sandbox_dir).resolve() if sandbox_dir else None
        self.python_executable = python_executable or sys.executable
        self.docker_image = docker_image
        self._exit_stack = AsyncExitStack()
        # One stack per server, so the most recent one can be shut down on its own.
        self._server_stacks: dict[str, AsyncExitStack] = {}
        self._sessions: dict[str, ClientSession] = {}
        self._containers: dict[str, str] = {}
        self._tools: dict[str, RegisteredTool] = {}
        self._server_tool_names: dict[str, list[str]] = {}
        self._closed = False

    async def __aenter__(self) -> MCPManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    @property
    def servers(self) -> list[str]:
        return list(self._sessions.keys())

    async def start_server(
        self,
        name: str,
        script_path: str | Path,
        *,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        command: str | None = None,
        isolation: IsolationMode = "host",
        input_files: Mapping[str, Path] | None = None,
        output_dir: str | Path | None = None,
    ) -> list[RegisteredTool]:
        """Spawn a stdio MCP server, initialize its session, and register its tools.

        Use ``isolation="docker"`` for any generated or untrusted MCP server.
        """
        if name in self._sessions:
            raise ValueError(f"MCP server '{name}' is already registered.")
        if isolation not in ("host", "docker"):
            raise ValueError(f"Unknown isolation mode: '{isolation}'. Expected 'host' or 'docker'.")

        resolved_script = Path(script_path)
        if not resolved_script.is_absolute():
            resolved_script = (self.repo_root / resolved_script).resolve()
        if not resolved_script.exists():
            raise FileNotFoundError(f"MCP server script not found: {resolved_script}")

        stack = AsyncExitStack()
        container_name: str | None = None
        try:
            if isolation == "docker":
                container_name, session = await stack.enter_async_context(
                    open_docker_mcp_session(
                        resolved_script,
                        image=self.docker_image,
                        input_files=input_files,
                        output_dir=output_dir,
                        server_args=args,
                        env=env,
                        cwd=self.repo_root,
                    )
                )
            else:
                # Do not hand API keys and other parent secrets to server processes.
                server_env = get_default_environment()
                if self.sandbox_dir is not None:
                    self.sandbox_dir.mkdir(parents=True, exist_ok=True)
                    server_env["SANDBOX_DIR"] = str(self.sandbox_dir)
                if env:
                    server_env.update(env)
                cmd = command or self.python_executable
                params = StdioServerParameters(
                    command=cmd,
                    args=[str(resolved_script), *(args or [])],
                    env=server_env,
                    cwd=str(self.repo_root),
                )
                read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                await session.initialize()
            registered = await self._index_server_tools(name, session)
        except BaseException:
            # A server that failed to start must not linger or poison a later close().
            try:
                await stack.aclose()
            finally:
                if container_name is not None:
                    remove_container(container_name)
            raise

        self._exit_stack.push_async_callback(stack.aclose)
        self._server_stacks[name] = stack
        self._sessions[name] = session
        if container_name is not None:
            self._containers[name] = container_name
        return registered

    async def unregister_server(self, name: str) -> None:
        """Shut down the most recently started server and drop its tools.

        Stdio transports nest, so only the latest server can be closed on its own.
        """
        if name not in self._sessions:
            raise ValueError(f"MCP server '{name}' is not registered.")
        latest = next(reversed(self._sessions))
        if name != latest:
            raise RuntimeError(f"Only the most recent server ('{latest}') can be unregistered.")

        stack = self._server_stacks.pop(name)
        container_name = self._containers.pop(name, None)
        try:
            await stack.aclose()
        finally:
            if container_name is not None:
                remove_container(container_name)
            del self._sessions[name]
            for tool_name in self._server_tool_names.pop(name, []):
                self._tools.pop(tool_name, None)

    async def register_server(
        self,
        name: str,
        script_path: str | Path,
        *,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        command: str | None = None,
        isolation: IsolationMode = "host",
        input_files: Mapping[str, Path] | None = None,
        output_dir: str | Path | None = None,
    ) -> list[RegisteredTool]:
        """Dynamically start and register an MCP server at runtime."""
        return await self.start_server(
            name,
            script_path,
            args=args,
            env=env,
            command=command,
            isolation=isolation,
            input_files=input_files,
            output_dir=output_dir,
        )

    async def register_generated_server(
        self,
        name: str,
        script_path: str | Path,
        *,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        input_files: Mapping[str, Path] | None = None,
        output_dir: str | Path | None = None,
    ) -> list[RegisteredTool]:
        """Register an LLM-generated MCP server strictly inside a hardened Docker container."""
        return await self.start_server(
            name,
            script_path,
            args=args,
            env=env,
            isolation="docker",
            input_files=input_files,
            output_dir=output_dir,
        )

    async def start_all(self, server_configs: dict[str, MCPServerConfig]) -> None:
        """Start all configured MCP servers."""
        for name, cfg in server_configs.items():
            await self.start_server(name, cfg.script, args=cfg.args, env=cfg.env)

    async def _index_server_tools(self, server_name: str, session: ClientSession) -> list[RegisteredTool]:
        response = await session.list_tools()
        # Drop any previous entries for this server before re-indexing.
        for old_name in self._server_tool_names.pop(server_name, []):
            self._tools.pop(old_name, None)

        registered: list[RegisteredTool] = []
        for tool in response.tools:
            remote_name = tool.name
            public_name = remote_name
            if public_name in self._tools and self._tools[public_name].server_name != server_name:
                public_name = f"{server_name}__{remote_name}"
            entry = RegisteredTool(
                public_name=public_name,
                server_name=server_name,
                remote_name=remote_name,
                description=getattr(tool, "description", None) or "",
                input_schema=extract_input_schema(tool),
            )
            self._tools[public_name] = entry
            registered.append(entry)

        self._server_tool_names[server_name] = [t.public_name for t in registered]
        return registered

    async def list_tools(self, *, refresh: bool = False) -> list[RegisteredTool]:
        """Return all registered tools across active servers, optionally refreshing via list_tools."""
        if refresh:
            for server_name, session in self._sessions.items():
                await self._index_server_tools(server_name, session)
        return list(self._tools.values())

    def get_openai_tools(self) -> list[dict[str, Any]]:
        """Return all currently registered tools in OpenAI function-calling format."""
        return [
            mcp_tool_to_openai(t.public_name, t.description, t.input_schema)
            for t in self._tools.values()
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolCallResult:
        """Validate arguments against the tool's JSON Schema and route the call to its MCP server."""
        args = {} if arguments is None else arguments
        start = time.perf_counter()

        entry = self._tools.get(name)
        if entry is None:
            return ToolCallResult(
                ok=False,
                tool_name=name,
                server_name=None,
                content="",
                error=f"Unknown tool: '{name}'. Available tools: {sorted(self._tools.keys())}",
                validation_failed=True,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        valid, err_msg = validate_arguments(args, entry.input_schema)
        if not valid:
            return ToolCallResult(
                ok=False,
                tool_name=name,
                server_name=entry.server_name,
                content="",
                error=err_msg,
                validation_failed=True,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        session = self._sessions[entry.server_name]
        try:
            raw_result = await session.call_tool(entry.remote_name, args)
            text_out, structured = _format_mcp_content(raw_result)
            is_error = bool(getattr(raw_result, "is_error", False) or getattr(raw_result, "isError", False))
            latency_ms = (time.perf_counter() - start) * 1000
            if is_error:
                return ToolCallResult(
                    ok=False,
                    tool_name=name,
                    server_name=entry.server_name,
                    content=text_out,
                    structured_content=structured,
                    error=text_out or "Tool execution returned an error.",
                    latency_ms=latency_ms,
                )
            return ToolCallResult(
                ok=True,
                tool_name=name,
                server_name=entry.server_name,
                content=text_out,
                structured_content=structured,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            return ToolCallResult(
                ok=False,
                tool_name=name,
                server_name=entry.server_name,
                content="",
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000,
            )

    async def close(self) -> None:
        """Cleanly shut down all active MCP server sessions and remove any Docker containers."""
        if self._closed:
            return
        self._closed = True
        containers = list(self._containers.values())
        self._containers.clear()
        try:
            await self._exit_stack.aclose()
        finally:
            for container_name in containers:
                remove_container(container_name)
            self._server_stacks.clear()
            self._sessions.clear()
            self._tools.clear()
            self._server_tool_names.clear()
