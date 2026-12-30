"""Capability Gap Detection Agent: decides whether existing MCP tools suffice or specifies a new server."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from agents.discovery import DiscoveryReport
from agents.tool_user import ChatClient

_SERVER_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,50}$")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

GAP_DETECTOR_SYSTEM_PROMPT = (
    "You are a capability gap analyzer for an MCP tool ecosystem. "
    "Given a user task and the currently registered MCP tools, decide whether the existing tools "
    "are sufficient to solve the task or whether a new MCP server is needed.\n"
    "Respond ONLY with a valid JSON object matching this schema:\n"
    "{\n"
    '  "status": "covered" | "gap_detected",\n'
    '  "rationale": "short explanation",\n'
    '  "matched_tools": ["existing_tool_name"],\n'
    '  "capability": null | {\n'
    '    "server_name": "snake_case_name",\n'
    '    "rationale": "why existing tools cannot cover this",\n'
    '    "needs_file_access": false,\n'
    '    "tools": [\n'
    "      {\n"
    '        "name": "tool_name",\n'
    '        "description": "what it does",\n'
    '        "input_schema": {"type": "object", "properties": {...}, "required": [...]},\n'
    '        "smoke_tests": [\n'
    '          {"arguments": {...}, "expect_ok": true, "expected_substring": "optional"}\n'
    "        ]\n"
    "      }\n"
    "    ]\n"
    "  }\n"
    "}\n"
    "Rules:\n"
    "- Set capability to null when status is 'covered'.\n"
    "- Provide at least 1 tool when status is 'gap_detected'.\n"
    "- Every tool needs at least 1 smoke test with expect_ok true. Set expected_substring only if you "
    "are certain of the output; never guess file contents you have not seen.\n"
    "- input_files lists the only files a new server can read. If the task needs one, set "
    "needs_file_access to true and pass the file name exactly as listed (e.g. \"sales.csv\").\n"
    "- Also set needs_file_access to true if a new server must write files.\n"
    "- Prefer 'covered' if existing tools can reasonably solve the task by composing calls."
)


def strip_code_fence(text: str) -> str:
    """Remove outer markdown code fences if the LLM wrapped JSON or Python code."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return _CODE_FENCE_RE.sub("", stripped).strip()


class SmokeTestCase(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)
    expect_ok: bool = True
    expected_substring: str | None = None


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    smoke_tests: list[SmokeTestCase] = Field(min_length=1)

    @field_validator("smoke_tests")
    @classmethod
    def _require_success_case(cls, value: list[SmokeTestCase]) -> list[SmokeTestCase]:
        if not any(case.expect_ok for case in value):
            raise ValueError("At least one smoke test with expect_ok=true is required.")
        return value

    @field_validator("name")
    @classmethod
    def _validate_tool_name(cls, value: str) -> str:
        if not _TOOL_NAME_RE.match(value):
            raise ValueError(f"Invalid tool name '{value}'. Must match {_TOOL_NAME_RE.pattern}.")
        return value


class CapabilitySpec(BaseModel):
    server_name: str
    rationale: str
    tools: list[ToolSpec] = Field(min_length=1)
    needs_file_access: bool = False

    @field_validator("tools")
    @classmethod
    def _unique_tool_names(cls, value: list[ToolSpec]) -> list[ToolSpec]:
        names = [t.name for t in value]
        if len(names) != len(set(names)):
            raise ValueError("Tool names must be unique within a capability.")
        return value

    @field_validator("server_name")
    @classmethod
    def _validate_server_name(cls, value: str) -> str:
        if not _SERVER_NAME_RE.match(value):
            raise ValueError(f"Invalid server name '{value}'. Must match {_SERVER_NAME_RE.pattern}.")
        return value


class GapDecision(BaseModel):
    status: Literal["covered", "gap_detected"]
    rationale: str
    matched_tools: list[str] = Field(default_factory=list)
    capability: CapabilitySpec | None = None

    @field_validator("capability")
    @classmethod
    def _require_capability_on_gap(cls, value: CapabilitySpec | None, info: Any) -> CapabilitySpec | None:
        status = info.data.get("status")
        if status == "gap_detected" and value is None:
            raise ValueError("capability must be provided when status is 'gap_detected'.")
        if status == "covered" and value is not None:
            return None
        return value


class GapDetectorAgent:
    """Uses an LLM (JSON-in-prompt + Pydantic validation) to detect missing MCP capabilities."""

    def __init__(self, llm: ChatClient, *, max_parse_retries: int = 1) -> None:
        self.llm = llm
        self.max_parse_retries = max_parse_retries

    async def analyze(
        self,
        task: str,
        discovery: DiscoveryReport,
        *,
        input_files: Sequence[str] = (),
    ) -> GapDecision:
        user_payload = json.dumps(
            {
                "task": task,
                "input_files": list(input_files),
                "available_servers": discovery.available_servers,
                "total_tools": discovery.total_tools,
                "candidate_tools": discovery.to_summary_list(),
            },
            indent=2,
            ensure_ascii=False,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": GAP_DETECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": f"Analyze this task and available tools:\n{user_payload}"},
        ]

        last_error: str = ""
        for attempt in range(self.max_parse_retries + 1):
            response = await self.llm.chat(messages, tools=None)
            raw = response.content or ""
            cleaned = strip_code_fence(raw)
            try:
                parsed = json.loads(cleaned)
                return GapDecision.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_parse_retries:
                    messages.append({"role": "assistant", "content": raw})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your response failed validation: {last_error}\n"
                                "Return ONLY a corrected JSON object matching the schema."
                            ),
                        }
                    )

        raise ValueError(f"GapDetectorAgent failed to produce valid GapDecision JSON: {last_error}")
