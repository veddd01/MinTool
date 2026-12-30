"""End-to-end mocked tests for BuilderOrchestrator and eval runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agents import (
    BuilderOrchestrator,
    GapDetectorAgent,
    LLMResponse,
    NormalizedToolCall,
    ServerBuilderAgent,
    ServerValidatorAgent,
    ToolDiscoveryAgent,
    ToolUseAgent,
)
from eval.runner import evaluate_tasks
from mcp_layer import RegisteredTool, ToolCallResult
from tasks.schema import EvalTask


class SequenceLLM:
    def __init__(self, responses: list[LLMResponse], model: str = "seq-model") -> None:
        self.model = model
        self._responses = list(responses)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        return self._responses.pop(0)


class InMemoryMCPManager:
    def __init__(self, *, sandbox_dir: Path | None = None) -> None:
        self.sandbox_dir = sandbox_dir
        self.servers: list[str] = ["calculator"]
        self._tools: list[RegisteredTool] = [
            RegisteredTool("calculate", "calculator", "calculate", "Evaluate math.", {"type": "object", "properties": {"expression": {"type": "string"}}})
        ]
        self.generated_registered: list[str] = []
        self.seen_mounts: list[tuple[dict[str, Path] | None, Path | None]] = []
        self.unregistered: list[str] = []

    async def __aenter__(self) -> InMemoryMCPManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def start_server(
        self,
        name: str,
        script_path: str | Path,
        *,
        isolation: str = "host",
        input_files: dict[str, Path] | None = None,
        output_dir: Path | None = None,
        **kwargs: Any,
    ) -> list[RegisteredTool]:
        assert isolation == "docker"
        self.seen_mounts.append((input_files, output_dir))
        return [
            RegisteredTool("base64_encode", name, "base64_encode", "Encode text.", {"type": "object", "properties": {"text": {"type": "string"}}})
        ]

    async def register_generated_server(
        self,
        name: str,
        script_path: str | Path,
        *,
        input_files: dict[str, Path] | None = None,
        output_dir: Path | None = None,
        **kwargs: Any,
    ) -> list[RegisteredTool]:
        self.generated_registered.append(name)
        self.seen_mounts.append((input_files, output_dir))
        tool = RegisteredTool("base64_encode", name, "base64_encode", "Encode text.", {"type": "object", "properties": {"text": {"type": "string"}}})
        self._tools.append(tool)
        self.servers.append(name)
        return [tool]

    async def unregister_server(self, name: str) -> None:
        self.unregistered.append(name)
        self.servers.remove(name)
        self._tools = [t for t in self._tools if t.server_name != name]

    async def list_tools(self, *, refresh: bool = False) -> list[RegisteredTool]:
        return list(self._tools)

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": t.public_name, "parameters": t.input_schema}} for t in self._tools]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolCallResult:
        if name == "base64_encode":
            return ToolCallResult(ok=True, tool_name=name, server_name="encoding_tools", content="aGk=")
        return ToolCallResult(ok=True, tool_name=name, server_name="calculator", content="42")


_BAD_CODE = "import os\nfrom mcp.server.mcpserver import MCPServer\nmcp = MCPServer('encoding_tools')\nmcp.run()\n"
_GOOD_CODE = (
    "import base64\n"
    "from mcp.server.mcpserver import MCPServer\n"
    "mcp = MCPServer('encoding_tools')\n"
    "@mcp.tool()\n"
    "def base64_encode(text: str) -> str:\n"
    "    return base64.b64encode(text.encode()).decode()\n"
    "if __name__ == '__main__':\n"
    "    mcp.run(transport='stdio')\n"
)


async def test_orchestrator_gap_repair_register_and_eval(tmp_path: Path) -> None:
    mgr = InMemoryMCPManager()

    gap_json = json.dumps(
        {
            "status": "gap_detected",
            "rationale": "Missing base64 tool.",
            "matched_tools": [],
            "capability": {
                "server_name": "encoding_tools",
                "rationale": "Need base64.",
                "needs_file_access": False,
                "tools": [
                    {
                        "name": "base64_encode",
                        "description": "Encode text to base64.",
                        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                        "smoke_tests": [{"arguments": {"text": "hi"}, "expect_ok": True, "expected_substring": "aGk="}],
                    }
                ],
            },
        }
    )
    covered_json = json.dumps(
        {
            "status": "covered",
            "rationale": "calculator covers arithmetic.",
            "matched_tools": ["calculate"],
            "capability": None,
        }
    )

    orchestrator = BuilderOrchestrator(
        mcp_manager=mgr,  # type: ignore[arg-type]
        discovery=ToolDiscoveryAgent(mgr),  # type: ignore[arg-type]
        gap_detector=GapDetectorAgent(SequenceLLM([LLMResponse(content=gap_json), LLMResponse(content=covered_json)])),
        builder=ServerBuilderAgent(SequenceLLM([LLMResponse(content=_BAD_CODE), LLMResponse(content=_GOOD_CODE)]), tmp_path / "gen"),
        validator=ServerValidatorAgent(manager_factory=lambda: mgr),
        executor=ToolUseAgent(
            SequenceLLM(
                [
                    LLMResponse(
                        content=None,
                        tool_calls=[NormalizedToolCall(id="c1", name="base64_encode", arguments_raw='{"text": "hi"}')],
                    ),
                    LLMResponse(content="Base64 is aGk="),
                    LLMResponse(content="The result is 42."),
                ]
            ),
            mgr,  # type: ignore[arg-type]
        ),
        max_repair_attempts=3,
    )

    tasks = [
        EvalTask(id="t1", prompt="Base64 encode 'hi'", split="eval", requires_new_server=True, expected_substrings=["aGk="]),
        EvalTask(id="t2", prompt="What is 6 * 7?", split="eval", requires_new_server=False, expected_substrings=["42"]),
    ]
    report_path = tmp_path / "report.json"
    summary = await evaluate_tasks(orchestrator, tasks, report_path=report_path)

    assert mgr.generated_registered == ["encoding_tools"]
    assert summary.total_tasks == 2
    assert summary.completed == 2
    assert summary.answer_passed == 2
    assert summary.gap_accuracy == 1.0
    assert summary.builder_first_pass_rate == 0.0  # succeeded on repair attempt 2
    assert summary.builder_eventual_pass_rate == 1.0
    assert report_path.exists()


async def test_orchestrator_covered_skips_builder(tmp_path: Path) -> None:
    mgr = InMemoryMCPManager()
    covered_json = json.dumps(
        {"status": "covered", "rationale": "calculator works", "matched_tools": ["calculate"], "capability": None}
    )

    class FailIfCalledBuilder(ServerBuilderAgent):
        async def build(self, spec: Any, *, attempt: int = 1) -> Any:
            raise AssertionError("Builder must not be called when task is covered")

    orchestrator = BuilderOrchestrator(
        mcp_manager=mgr,  # type: ignore[arg-type]
        discovery=ToolDiscoveryAgent(mgr),  # type: ignore[arg-type]
        gap_detector=GapDetectorAgent(SequenceLLM([LLMResponse(content=covered_json)])),
        builder=FailIfCalledBuilder(SequenceLLM([]), tmp_path / "gen"),
        validator=ServerValidatorAgent(manager_factory=lambda: mgr),
        executor=ToolUseAgent(SequenceLLM([LLMResponse(content="42")]), mgr),  # type: ignore[arg-type]
    )
    res = await orchestrator.run("Compute 6 * 7")
    assert res.build_attempts == 0
    assert res.registered_server is None
    assert mgr.generated_registered == []
    assert res.trajectory.final_answer == "42"


async def test_orchestrator_repair_exhausted_no_registration(tmp_path: Path) -> None:
    mgr = InMemoryMCPManager()
    gap_json = json.dumps(
        {
            "status": "gap_detected",
            "rationale": "Missing tool.",
            "matched_tools": [],
            "capability": {
                "server_name": "bad_tools",
                "rationale": "test",
                "needs_file_access": False,
                "tools": [{"name": "do_x", "description": "x", "input_schema": {"type": "object", "properties": {}}, "smoke_tests": [{"arguments": {}}]}],
            },
        }
    )
    orchestrator = BuilderOrchestrator(
        mcp_manager=mgr,  # type: ignore[arg-type]
        discovery=ToolDiscoveryAgent(mgr),  # type: ignore[arg-type]
        gap_detector=GapDetectorAgent(SequenceLLM([LLMResponse(content=gap_json)])),
        builder=ServerBuilderAgent(SequenceLLM([LLMResponse(content=_BAD_CODE), LLMResponse(content=_BAD_CODE)]), tmp_path / "gen"),
        validator=ServerValidatorAgent(manager_factory=lambda: mgr),
        executor=ToolUseAgent(SequenceLLM([LLMResponse(content="Could not build tool.")]), mgr),  # type: ignore[arg-type]
        max_repair_attempts=2,
    )
    res = await orchestrator.run("Do X")
    assert res.build_attempts == 2
    assert res.validation is not None and not res.validation.ok
    assert res.registered_server is None
    assert mgr.generated_registered == []
    assert "bad_tools" not in mgr.servers


def _gap(server_name: str = "encoding_tools", *, needs_file_access: bool = False) -> str:
    return json.dumps(
        {
            "status": "gap_detected",
            "rationale": "Missing tool.",
            "capability": {
                "server_name": server_name,
                "rationale": "test",
                "needs_file_access": needs_file_access,
                "tools": [
                    {
                        "name": "base64_encode",
                        "description": "Encode text.",
                        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
                        "smoke_tests": [{"arguments": {"text": "hi"}, "expected_substring": "aGk="}],
                    }
                ],
            },
        }
    )


def _orchestrator(mgr: InMemoryMCPManager, gap: str, builder_out: list[str], out_dir: Path) -> BuilderOrchestrator:
    return BuilderOrchestrator(
        mcp_manager=mgr,  # type: ignore[arg-type]
        discovery=ToolDiscoveryAgent(mgr),  # type: ignore[arg-type]
        gap_detector=GapDetectorAgent(SequenceLLM([LLMResponse(content=gap)])),
        builder=ServerBuilderAgent(SequenceLLM([LLMResponse(content=c) for c in builder_out]), out_dir),
        validator=ServerValidatorAgent(manager_factory=lambda: mgr),
        executor=ToolUseAgent(SequenceLLM([LLMResponse(content="done")]), mgr),  # type: ignore[arg-type]
    )


async def test_orchestrator_scopes_files_to_the_task(tmp_path: Path) -> None:
    sandbox_dir = (tmp_path / "sandbox").resolve()
    (sandbox_dir / "inputs").mkdir(parents=True)
    (sandbox_dir / "inputs" / "sales.csv").write_text("a\n", encoding="utf-8")
    (sandbox_dir / "inputs" / "other.csv").write_text("b\n", encoding="utf-8")
    mgr = InMemoryMCPManager(sandbox_dir=sandbox_dir)
    orch = _orchestrator(mgr, _gap(needs_file_access=True), [_GOOD_CODE], tmp_path / "gen")

    res = await orch.run("Encode file", input_files=["sales.csv"])

    expected = {"sales.csv": sandbox_dir / "inputs" / "sales.csv"}
    (smoke_inputs, smoke_out), (real_inputs, real_out) = mgr.seen_mounts
    assert smoke_inputs == expected and real_inputs == expected
    assert real_out is not None
    assert real_out.parent == sandbox_dir / "outputs" / "generated_server_results" / "encoding_tools"
    assert smoke_out != real_out
    assert res.registered_server == "encoding_tools"
    assert mgr.unregistered == ["encoding_tools"]  # not reusable by a later task


async def test_orchestrator_keeps_pure_compute_server(tmp_path: Path) -> None:
    mgr = InMemoryMCPManager()
    await _orchestrator(mgr, _gap(), [_GOOD_CODE], tmp_path / "gen").run("Encode 'hi'")
    assert mgr.seen_mounts == [(None, None), (None, None)]
    assert mgr.unregistered == []
    assert "encoding_tools" in mgr.servers


async def test_orchestrator_rejects_unauthorized_input_before_any_llm_call(tmp_path: Path) -> None:
    (tmp_path / "inputs").mkdir()
    (tmp_path / "secret.txt").write_text("x", encoding="utf-8")
    mgr = InMemoryMCPManager(sandbox_dir=tmp_path)
    orch = _orchestrator(mgr, _gap(), [], tmp_path / "gen")
    with pytest.raises(ValueError):
        await orch.run("read it", input_files=["../secret.txt"])
    assert mgr.seen_mounts == []


async def test_orchestrator_name_collision_preserves_existing_server(tmp_path: Path) -> None:
    mgr = InMemoryMCPManager()
    res = await _orchestrator(mgr, _gap("calculator"), [], tmp_path / "gen").run("task")

    assert res.validation is not None and res.validation.stage == "registration"
    assert res.registered_server is None and res.build_attempts == 0
    assert mgr.servers == ["calculator"]
    assert [t.public_name for t in await mgr.list_tools()] == ["calculate"]
    assert not (tmp_path / "gen" / "calculator.py").exists()
    assert res.trajectory.finished  # the task still runs with the existing tools


async def test_orchestrator_registration_error_is_controlled(tmp_path: Path) -> None:
    class RejectingManager(InMemoryMCPManager):
        async def register_generated_server(self, name: str, script_path: Any, **kwargs: Any) -> Any:
            raise ValueError(f"MCP server '{name}' is already registered.")

    mgr = RejectingManager()
    res = await _orchestrator(mgr, _gap(), [_GOOD_CODE], tmp_path / "gen").run("task")
    assert res.validation is not None and res.validation.stage == "registration"
    assert res.registered_server is None
    assert mgr.servers == ["calculator"]


async def test_orchestrator_builder_error_counts_as_failed_build(tmp_path: Path) -> None:
    mgr = InMemoryMCPManager()
    res = await _orchestrator(mgr, _gap(), [], tmp_path / "gen").run("task")  # LLM has no reply
    assert res.validation is not None and res.validation.stage == "build"
    assert res.build_attempts == 1 and res.registered_server is None


async def test_eval_runner_reproducible_across_runs(tmp_path: Path) -> None:
    covered_json = json.dumps(
        {"status": "covered", "rationale": "ok", "matched_tools": ["calculate"], "capability": None}
    )
    tasks = [EvalTask(id="t1", prompt="6 * 7", split="eval", requires_new_server=False, expected_substrings=["42"])]

    async def run_once():
        mgr = InMemoryMCPManager()
        orch = BuilderOrchestrator(
            mcp_manager=mgr,  # type: ignore[arg-type]
            discovery=ToolDiscoveryAgent(mgr),  # type: ignore[arg-type]
            gap_detector=GapDetectorAgent(SequenceLLM([LLMResponse(content=covered_json)])),
            builder=ServerBuilderAgent(SequenceLLM([]), tmp_path / "gen"),
            validator=ServerValidatorAgent(manager_factory=lambda: mgr),
            executor=ToolUseAgent(SequenceLLM([LLMResponse(content="42")]), mgr),  # type: ignore[arg-type]
        )
        return await evaluate_tasks(orch, tasks)

    s1 = await run_once()
    s2 = await run_once()
    assert s1.total_tasks == s2.total_tasks
    assert s1.completed == s2.completed
    assert s1.answer_passed == s2.answer_passed
    assert s1.gap_accuracy == s2.gap_accuracy
    assert s1.invalid_call_rate == s2.invalid_call_rate
    assert s1.results == s2.results
