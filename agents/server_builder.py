"""MCP Server Builder Agent: generates standalone MCPServer Python scripts from a CapabilitySpec."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.gap_detector import CapabilitySpec, strip_code_fence
from agents.tool_user import ChatClient
from mcp_layer.mounts import CONTAINER_INPUT_DIR, CONTAINER_OUTPUT_DIR

SERVER_BUILDER_SYSTEM_PROMPT = (
    "You are an expert Python developer building a standalone MCP server using mcp v2.\n"
    "Output ONLY valid Python source code (no prose, no markdown explanation).\n"
    "Requirements:\n"
    "1. Import MCPServer via: `from mcp.server.mcpserver import MCPServer`\n"
    "2. Instantiate `mcp = MCPServer(\"<server_name>\", instructions=\"...\")`\n"
    "3. Decorate every required tool with `@mcp.tool()`, using explicit Python type hints and clear docstrings.\n"
    "4. Match every tool name and input parameter name/type in the provided CapabilitySpec exactly.\n"
    "5. Use only the Python standard library and `mcp` (no subprocess, os, sys, socket, urllib, requests, "
    "eval, exec, getattr, setattr, delattr, or filesystem access unless strictly required).\n"
    "6. Validate inputs cleanly and raise ValueError on invalid inputs.\n"
    "7. End the file with:\n"
    '   if __name__ == "__main__":\n'
    '       mcp.run(transport="stdio")\n'
)


def _filesystem_note(spec: CapabilitySpec, input_files: Sequence[str]) -> str:
    if not spec.needs_file_access:
        return ""
    return (
        "\n\nFilesystem inside the container (use pathlib; os and sys are not allowed):\n"
        f"- Read-only inputs in {CONTAINER_INPUT_DIR}/: {json.dumps(list(input_files))}. "
        "Tool arguments take these names; reject any path that resolves outside that folder.\n"
        f"- Write files only under {CONTAINER_OUTPUT_DIR}/. Everything else is read-only or unavailable."
    )


@dataclass(frozen=True)
class BuildArtifact:
    server_name: str
    script_path: Path
    code: str
    attempt: int
    repair_feedback: str | None = None


class ServerBuilderAgent:
    """Generates and iteratively repairs MCP server scripts strictly inside output_dir."""

    def __init__(self, llm: ChatClient, output_dir: str | Path) -> None:
        self.llm = llm
        self.output_dir = Path(output_dir).resolve()

    def _resolve_script_path(self, server_name: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        candidate = (self.output_dir / f"{server_name}.py").resolve()
        if not candidate.is_relative_to(self.output_dir):
            raise ValueError(f"Generated server path escapes output_dir: '{server_name}'")
        return candidate

    def _write_artifact(
        self,
        server_name: str,
        code: str,
        *,
        attempt: int,
        repair_feedback: str | None = None,
    ) -> BuildArtifact:
        script_path = self._resolve_script_path(server_name)
        script_path.write_text(code.rstrip() + "\n", encoding="utf-8")
        try:
            script_path.chmod(0o644)  # readable by unprivileged container user on POSIX
        except OSError:
            pass
        return BuildArtifact(
            server_name=server_name,
            script_path=script_path,
            code=code,
            attempt=attempt,
            repair_feedback=repair_feedback,
        )

    async def build(
        self,
        spec: CapabilitySpec,
        *,
        attempt: int = 1,
        input_files: Sequence[str] = (),
    ) -> BuildArtifact:
        spec_json = json.dumps(spec.model_dump(), indent=2, ensure_ascii=False)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SERVER_BUILDER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Generate the MCP server '{spec.server_name}' implementing this spec:\n{spec_json}"
                    f"{_filesystem_note(spec, input_files)}"
                ),
            },
        ]
        response = await self.llm.chat(messages, tools=None)
        code = strip_code_fence(response.content or "")
        return self._write_artifact(spec.server_name, code, attempt=attempt)

    async def repair(
        self,
        spec: CapabilitySpec,
        previous_code: str,
        errors: list[str],
        *,
        attempt: int,
        input_files: Sequence[str] = (),
    ) -> BuildArtifact:
        spec_json = json.dumps(spec.model_dump(), indent=2, ensure_ascii=False)
        feedback = "\n".join(f"- {e}" for e in errors)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SERVER_BUILDER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Spec for '{spec.server_name}':\n{spec_json}"
                    f"{_filesystem_note(spec, input_files)}\n\n"
                    f"Previous generated code:\n```python\n{previous_code}\n```\n\n"
                    f"Validation failed with these errors:\n{feedback}\n\n"
                    "Fix every error and return ONLY the complete corrected Python file."
                ),
            },
        ]
        response = await self.llm.chat(messages, tools=None)
        code = strip_code_fence(response.content or "")
        return self._write_artifact(
            spec.server_name,
            code,
            attempt=attempt,
            repair_feedback=feedback,
        )
