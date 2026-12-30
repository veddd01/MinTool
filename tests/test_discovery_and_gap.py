"""Unit tests for ToolDiscoveryAgent and GapDetectorAgent."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from agents import (
    CapabilitySpec,
    DiscoveryReport,
    GapDetectorAgent,
    LLMResponse,
    ToolDiscoveryAgent,
)
from mcp_layer import RegisteredTool


class FakeLLM:
    def __init__(self, contents: list[str]) -> None:
        self.model = "fake-llm"
        self._contents = list(contents)
        self.calls = 0

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(content=self._contents.pop(0))


class FakeManager:
    def __init__(self, tools: list[RegisteredTool]) -> None:
        self._tools = tools
        self.servers = sorted({t.server_name for t in tools})

    async def list_tools(self, *, refresh: bool = False) -> list[RegisteredTool]:
        return list(self._tools)


async def test_discovery_ranks_matching_tools_first() -> None:
    tools = [
        RegisteredTool("word_count", "text_utils", "word_count", "Count words in text.", {"properties": {"text": {}}}),
        RegisteredTool("csv_summary", "csv_tools", "csv_summary", "Summarize a CSV file.", {"properties": {"path": {}}}),
        RegisteredTool("calculate", "calculator", "calculate", "Evaluate arithmetic expressions.", {"properties": {"expression": {}}}),
    ]
    agent = ToolDiscoveryAgent(FakeManager(tools))  # type: ignore[arg-type]
    report = await agent.discover("Summarize sales csv file")

    assert report.total_tools == 3
    assert report.matches[0].tool.public_name == "csv_summary"
    assert report.matches[0].score > report.matches[-1].score


async def test_gap_detector_parses_fenced_json_and_retries_once() -> None:
    bad_reply = "not valid json"
    good_reply = "```json\n" + json.dumps(
        {
            "status": "gap_detected",
            "rationale": "No base64 tool registered.",
            "matched_tools": [],
            "capability": {
                "server_name": "encoding_tools",
                "rationale": "Need base64 encode/decode.",
                "needs_file_access": False,
                "tools": [
                    {
                        "name": "base64_encode",
                        "description": "Encode UTF-8 text to base64.",
                        "input_schema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                        "smoke_tests": [
                            {"arguments": {"text": "hi"}, "expect_ok": True, "expected_substring": "aGk="}
                        ],
                    }
                ],
            },
        }
    ) + "\n```"

    llm = FakeLLM([bad_reply, good_reply])
    agent = GapDetectorAgent(llm, max_parse_retries=1)
    decision = await agent.analyze("Base64 encode 'hi'", DiscoveryReport(task="Base64 encode 'hi'"))

    assert llm.calls == 2
    assert decision.status == "gap_detected"
    assert decision.capability is not None
    assert decision.capability.server_name == "encoding_tools"


def test_capability_spec_rejects_traversal_server_name() -> None:
    with pytest.raises(ValidationError):
        CapabilitySpec(
            server_name="../escape",
            rationale="bad",
            tools=[{"name": "ok_tool", "description": "desc"}],  # type: ignore[list-item]
        )


async def test_gap_detector_exhausts_parse_retries() -> None:
    llm = FakeLLM(["garbage", "still garbage"])
    agent = GapDetectorAgent(llm, max_parse_retries=1)
    with pytest.raises(ValueError, match="failed to produce valid GapDecision JSON"):
        await agent.analyze("Do something", DiscoveryReport(task="Do something"))
    assert llm.calls == 2
