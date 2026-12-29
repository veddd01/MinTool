"""Unit tests for ToolUseAgent loop and TrajectoryLogger with a mocked LLM client."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents import LLMResponse, NormalizedToolCall, ToolUseAgent, TrajectoryLogger
from mcp_layer import MCPManager
from tasks.fixtures import seed_workspace


class FakeLLMClient:
    def __init__(self, responses: list[LLMResponse], model: str = "fake-model") -> None:
        self.model = model
        self._responses = list(responses)
        self.seen_tool_names: list[list[str]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.seen_tool_names.append([t["function"]["name"] for t in (tools or [])])
        return self._responses.pop(0)


async def test_agent_multi_turn_recovery_and_logging(tmp_path: Path) -> None:
    sandbox = seed_workspace(tmp_path / "sandbox")
    traj_dir = tmp_path / "trajectories"
    logger = TrajectoryLogger(trajectory_dir=traj_dir)

    responses = [
        # Turn 1: malformed JSON args -> agent should feed error back
        LLMResponse(
            content=None,
            tool_calls=[NormalizedToolCall(id="c1", name="calculate", arguments_raw="{bad json")],
        ),
        # Turn 2: schema-invalid args -> rejected by MCPManager validation
        LLMResponse(
            content=None,
            tool_calls=[NormalizedToolCall(id="c2", name="calculate", arguments_raw=json.dumps({"wrong": 1}))],
        ),
        # Turn 3: valid call
        LLMResponse(
            content=None,
            tool_calls=[NormalizedToolCall(id="c3", name="calculate", arguments_raw=json.dumps({"expression": "10 * 5"}))],
        ),
        # Turn 4: final answer
        LLMResponse(content="The answer is 50."),
    ]
    fake_llm = FakeLLMClient(responses)

    async with MCPManager(sandbox_dir=sandbox) as manager:
        await manager.start_server("calculator", "servers/calculator.py")
        agent = ToolUseAgent(fake_llm, manager, max_turns=6, trajectory_logger=logger)
        traj = await agent.run("What is 10 * 5?")

    assert traj.finished
    assert traj.stopped_reason == "final_answer"
    assert traj.final_answer == "The answer is 50."
    assert traj.turns == 4
    metrics = traj.metrics()
    assert metrics["total_calls"] == 3
    assert metrics["invalid_calls"] == 2
    assert metrics["failed_calls"] == 2

    saved_json = Path(traj.metadata["trajectory_path"])
    assert saved_json.exists()
    payload = json.loads(saved_json.read_text(encoding="utf-8"))
    assert payload["final_answer"] == "The answer is 50."
    assert (traj_dir / "trajectories.jsonl").exists()


async def test_agent_respects_max_turns(tmp_path: Path) -> None:
    sandbox = seed_workspace(tmp_path / "sandbox")
    loop_resp = LLMResponse(
        content=None,
        tool_calls=[NormalizedToolCall(id="cx", name="calculate", arguments_raw=json.dumps({"expression": "1+1"}))],
    )
    fake_llm = FakeLLMClient([loop_resp, loop_resp])

    async with MCPManager(sandbox_dir=sandbox) as manager:
        await manager.start_server("calculator", "servers/calculator.py")
        agent = ToolUseAgent(fake_llm, manager, max_turns=2)
        traj = await agent.run("Keep calling forever")

    assert not traj.finished
    assert traj.stopped_reason == "max_turns"
    assert traj.turns == 2
    assert len(traj.tool_calls) == 2


def test_trajectory_logger_redacts_secrets(tmp_path: Path) -> None:
    from agents.trajectory import Trajectory

    traj_dir = tmp_path / "trajectories"
    logger = TrajectoryLogger(trajectory_dir=traj_dir)
    traj = Trajectory(
        task="Check config api_key=supersecretvalue123",
        model="fake-model",
        final_answer="Token is sk-proj-1234567890abcdefghijklmnop and Bearer abcdefghijklmnopqrstuvwx",
        metadata={"api_key": "should-not-leak", "note": "ok"},
    )
    saved = logger.save(traj)
    raw_json = saved.read_text(encoding="utf-8")
    raw_jsonl = (traj_dir / "trajectories.jsonl").read_text(encoding="utf-8")

    for content in (raw_json, raw_jsonl):
        assert "supersecretvalue123" not in content
        assert "sk-proj-1234567890abcdefghijklmnop" not in content
        assert "abcdefghijklmnopqrstuvwx" not in content
        assert "should-not-leak" not in content
        assert "[REDACTED]" in content


def test_redact_secrets_preserves_training_data_distinctions() -> None:
    from agents.trajectory import redact_secrets

    # Must redact secrets in JSON strings, env vars, dicts, and quoted assignments.
    assert redact_secrets('{"api_key": "secret123"}') == '{"api_key": "[REDACTED]"}'
    assert redact_secrets("DB_PASSWORD=secret123") == "DB_PASSWORD=[REDACTED]"
    assert redact_secrets('DB_PASSWORD="my secret pass"') == 'DB_PASSWORD="[REDACTED]"'
    assert redact_secrets({"api_key": "secret123", "DB_PASSWORD": "pw"}) == {
        "api_key": "[REDACTED]",
        "DB_PASSWORD": "[REDACTED]",
    }
    assert redact_secrets({"properties": {"password": {"nested": "sk-proj-1234567890abcdefghijklmnop"}}}) == {
        "properties": {"password": {"nested": "[REDACTED]"}}
    }

    # Must preserve type hints, sentinels, prose, code calls, and JSON Schemas.
    assert redact_secrets("password: str") == "password: str"
    assert redact_secrets("credential = None") == "credential = None"
    assert redact_secrets("password: Enter your password") == "password: Enter your password"
    assert redact_secrets('api_key = os.getenv("OPENAI_API_KEY")') == 'api_key = os.getenv("OPENAI_API_KEY")'
    schema_dict = {"properties": {"password": {"type": "string"}}}
    assert redact_secrets(schema_dict) == schema_dict
    assert redact_secrets(json.dumps(schema_dict)) == json.dumps(schema_dict)
    assert redact_secrets('{"api_key": ""}') == '{"api_key": ""}'

    # Multiple assignments on the same line must be processed independently.
    assert redact_secrets("password: str api_key=realkey") == "password: str api_key=[REDACTED]"
    assert (
        redact_secrets("password: Enter your password api_key=realkey")
        == "password: Enter your password api_key=[REDACTED]"
    )
    assert (
        redact_secrets('api_key = os.getenv("OPENAI_API_KEY") DB_PASSWORD=secret123')
        == 'api_key = os.getenv("OPENAI_API_KEY") DB_PASSWORD=[REDACTED]'
    )
    assert (
        redact_secrets('DB_PASSWORD="my secret pass" api_key=realkey')
        == 'DB_PASSWORD="[REDACTED]" api_key=[REDACTED]'
    )
