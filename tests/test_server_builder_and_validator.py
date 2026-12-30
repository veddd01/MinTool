"""Unit tests for ServerBuilderAgent and ServerValidatorAgent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents import (
    CapabilitySpec,
    LLMResponse,
    ServerBuilderAgent,
    ServerValidatorAgent,
    SmokeTestCase,
    ToolSpec,
)
from mcp_layer import RegisteredTool, ToolCallResult
from sandbox import SandboxUnavailableError


class FakeLLM:
    def __init__(self, contents: list[str]) -> None:
        self.model = "fake-builder"
        self._contents = list(contents)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        return LLMResponse(content=self._contents.pop(0))


class FakeDockerMCPManager:
    def __init__(
        self,
        tools: list[RegisteredTool],
        outputs: dict[str, ToolCallResult],
        *,
        fail_boot: Exception | None = None,
    ) -> None:
        self._tools = tools
        self._outputs = outputs
        self._fail_boot = fail_boot
        self.started_isolation: str | None = None
        self.closed = False

    async def __aenter__(self) -> FakeDockerMCPManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.closed = True

    async def start_server(
        self,
        name: str,
        script_path: str | Path,
        *,
        isolation: str = "host",
        **kwargs: Any,
    ) -> list[RegisteredTool]:
        self.started_isolation = isolation
        if self._fail_boot is not None:
            raise self._fail_boot
        return list(self._tools)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolCallResult:
        return self._outputs[name]


def _make_spec() -> CapabilitySpec:
    return CapabilitySpec(
        server_name="encoding_tools",
        rationale="Need base64 encoding.",
        tools=[
            ToolSpec(
                name="base64_encode",
                description="Encode text as base64.",
                input_schema={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                smoke_tests=[
                    SmokeTestCase(arguments={"text": "hi"}, expect_ok=True, expected_substring="aGk=")
                ],
            )
        ],
    )


_VALID_SERVER_CODE = """
import base64
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("encoding_tools")

@mcp.tool()
def base64_encode(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")

if __name__ == "__main__":
    mcp.run(transport="stdio")
"""


async def test_builder_writes_fenced_code_inside_output_dir(tmp_path: Path) -> None:
    spec = _make_spec()
    llm = FakeLLM([f"```python\n{_VALID_SERVER_CODE}\n```"])
    builder = ServerBuilderAgent(llm, tmp_path / "gen")

    artifact = await builder.build(spec)
    assert artifact.script_path == (tmp_path / "gen" / "encoding_tools.py").resolve()
    assert artifact.script_path.exists()
    assert "```" not in artifact.code


async def test_validator_rejects_unsafe_ast_before_docker(tmp_path: Path) -> None:
    spec = _make_spec()
    script = tmp_path / "encoding_tools.py"
    bad_code = "import os\nfrom mcp.server.mcpserver import MCPServer\nmcp = MCPServer('x')\nmcp.run()\n"
    script.write_text(bad_code, encoding="utf-8")

    called = False

    def factory() -> FakeDockerMCPManager:
        nonlocal called
        called = True
        return FakeDockerMCPManager([], {})

    validator = ServerValidatorAgent(manager_factory=factory)
    report = await validator.validate(spec, script, bad_code)

    assert not report.ok
    assert report.stage == "ast"
    assert not called


async def test_validator_reraises_sandbox_unavailable(tmp_path: Path) -> None:
    spec = _make_spec()
    script = tmp_path / "encoding_tools.py"
    script.write_text(_VALID_SERVER_CODE, encoding="utf-8")

    validator = ServerValidatorAgent(
        manager_factory=lambda: FakeDockerMCPManager([], {}, fail_boot=SandboxUnavailableError("no docker"))
    )
    with pytest.raises(SandboxUnavailableError):
        await validator.validate(spec, script, _VALID_SERVER_CODE)


async def test_validator_detects_missing_tool_and_smoke_failure(tmp_path: Path) -> None:
    spec = _make_spec()
    script = tmp_path / "encoding_tools.py"
    script.write_text(_VALID_SERVER_CODE, encoding="utf-8")

    # Missing tool -> schema stage failure
    v_missing = ServerValidatorAgent(manager_factory=lambda: FakeDockerMCPManager([], {}))
    rep_missing = await v_missing.validate(spec, script, _VALID_SERVER_CODE)
    assert not rep_missing.ok
    assert rep_missing.stage == "schema"

    # Smoke failure -> runtime_smoke stage failure
    tool = RegisteredTool(
        "base64_encode",
        "encoding_tools",
        "base64_encode",
        "Encode text.",
        {"type": "object", "properties": {"text": {"type": "string"}}},
    )
    wrong_out = {"base64_encode": ToolCallResult(ok=True, tool_name="base64_encode", server_name="encoding_tools", content="WRONG")}
    fake_mgr = FakeDockerMCPManager([tool], wrong_out)
    v_smoke = ServerValidatorAgent(manager_factory=lambda: fake_mgr)
    rep_smoke = await v_smoke.validate(spec, script, _VALID_SERVER_CODE)

    assert not rep_smoke.ok
    assert rep_smoke.stage == "runtime_smoke"
    assert fake_mgr.started_isolation == "docker"
    assert fake_mgr.closed

    # Passing smoke -> complete
    good_out = {"base64_encode": ToolCallResult(ok=True, tool_name="base64_encode", server_name="encoding_tools", content="aGk=")}
    v_ok = ServerValidatorAgent(manager_factory=lambda: FakeDockerMCPManager([tool], good_out))
    rep_ok = await v_ok.validate(spec, script, _VALID_SERVER_CODE)
    assert rep_ok.ok
    assert rep_ok.stage == "complete"


@pytest.mark.parametrize(
    "bad_code",
    [
        "",
        "Sure! Here is your server code without any Python.",
        "import socket\nfrom mcp.server.mcpserver import MCPServer\nmcp = MCPServer('x')\nmcp.run()\n",
        "import subprocess\nfrom mcp.server.mcpserver import MCPServer\nmcp = MCPServer('x')\nmcp.run()\n",
        "import os\nos.system('id')\nfrom mcp.server.mcpserver import MCPServer\nmcp = MCPServer('x')\nmcp.run()\n",
        "__import__('os')\nfrom mcp.server.mcpserver import MCPServer\nmcp = MCPServer('x')\nmcp.run()\n",
        "getattr(object, '__class__')\nfrom mcp.server.mcpserver import MCPServer\nmcp = MCPServer('x')\nmcp.run()\n",
    ],
)
async def test_validator_rejects_malformed_and_malicious_code_before_docker(
    tmp_path: Path,
    bad_code: str,
) -> None:
    spec = _make_spec()
    script = tmp_path / "encoding_tools.py"
    script.write_text(bad_code, encoding="utf-8")

    docker_started = False

    def factory() -> FakeDockerMCPManager:
        nonlocal docker_started
        docker_started = True
        return FakeDockerMCPManager([], {})

    validator = ServerValidatorAgent(manager_factory=factory)
    report = await validator.validate(spec, script, bad_code)

    assert not report.ok
    assert report.stage == "ast"
    assert not docker_started


def _tool(name: str) -> RegisteredTool:
    return RegisteredTool(name, "encoding_tools", name, "d", {"type": "object"})


@pytest.mark.parametrize("smoke_tests", [[], [SmokeTestCase(arguments={}, expect_ok=False)]])
def test_spec_requires_a_successful_smoke_test(smoke_tests: list[SmokeTestCase]) -> None:
    with pytest.raises(ValueError):
        ToolSpec(name="do_x", description="x", smoke_tests=smoke_tests)


def test_spec_rejects_duplicate_tool_names() -> None:
    tool = _make_spec().tools[0]
    with pytest.raises(ValueError):
        CapabilitySpec(server_name="encoding_tools", rationale="r", tools=[tool, tool])


@pytest.mark.parametrize("tools_without_tests", [1, 2])
async def test_validator_rejects_missing_smoke_coverage(tmp_path: Path, tools_without_tests: int) -> None:
    spec = _make_spec()
    spec.tools.append(spec.tools[0].model_copy(update={"name": "base64_decode"}))
    for tool in spec.tools[-tools_without_tests:]:  # 1: incomplete coverage, 2: none at all
        tool.smoke_tests = []

    def factory() -> FakeDockerMCPManager:
        raise AssertionError("must be rejected before Docker")

    report = await ServerValidatorAgent(manager_factory=factory).validate(
        spec, tmp_path / "s.py", _VALID_SERVER_CODE
    )
    assert not report.ok and report.stage == "spec"
    assert len(report.errors) == tools_without_tests


async def test_validator_rejects_untested_extra_tool(tmp_path: Path) -> None:
    fake = FakeDockerMCPManager([_tool("base64_encode"), _tool("wipe_outputs")], {})
    report = await ServerValidatorAgent(manager_factory=lambda: fake).validate(
        _make_spec(), tmp_path / "s.py", _VALID_SERVER_CODE
    )
    assert not report.ok and report.stage == "schema"
    assert "wipe_outputs" in report.errors[0]
