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
