"""Prompted multi-turn tool-use agent operating over MCPManager."""

from __future__ import annotations

import json
from typing import Any, Protocol

from agents.llm_client import LLMResponse
from agents.trajectory import ToolCallRecord, Trajectory, TrajectoryLogger
from mcp_layer.manager import MCPManager

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful tool-using assistant. You have access to tools discovered dynamically over MCP. "
    "Use the tools whenever computation, file inspection, text processing, CSV analysis, or SQLite queries "
    "are needed. Read tool errors carefully and fix invalid arguments if a call fails. "
    "When you have enough information, provide a clear, concise final answer."
)


class ChatClient(Protocol):
    model: str

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


def _parse_json_arguments(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        return None, f"Malformed JSON tool arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, f"Tool arguments must decode to a JSON object, got {type(parsed).__name__}."
    return parsed, None


class ToolUseAgent:
    """Runs an LLM -> MCP tool call -> observation loop until final answer or turn limit."""

    def __init__(
        self,
        llm: ChatClient,
        mcp_manager: MCPManager,
        *,
        max_turns: int = 10,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        trajectory_logger: TrajectoryLogger | None = None,
    ) -> None:
        self.llm = llm
        self.mcp_manager = mcp_manager
        self.max_turns = max_turns
        self.system_prompt = system_prompt
        self.trajectory_logger = trajectory_logger

    async def run(self, task: str, *, metadata: dict[str, Any] | None = None) -> Trajectory:
        """Execute a single task and optionally persist the trajectory."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        trajectory = Trajectory(
            task=task,
            model=getattr(self.llm, "model", ""),
            messages=messages,
            metadata=dict(metadata) if metadata else {},
        )

        for turn in range(1, self.max_turns + 1):
            trajectory.turns = turn
            # Fetch tools each turn so dynamically registered servers appear immediately.
            openai_tools = self.mcp_manager.get_openai_tools()
            response = await self.llm.chat(messages, tools=openai_tools or None)
            messages.append(response.to_assistant_message())

            if not response.tool_calls:
                trajectory.final_answer = response.content or ""
                trajectory.finished = True
                trajectory.stopped_reason = "final_answer"
                break

            for tc in response.tool_calls:
                args, parse_err = _parse_json_arguments(tc.arguments_raw)
                if parse_err is not None or args is None:
                    error_msg = parse_err or "Invalid arguments."
                    trajectory.tool_calls.append(
                        ToolCallRecord(
                            turn=turn,
                            call_id=tc.id,
                            tool_name=tc.name,
                            server_name=None,
                            arguments=None,
                            raw_arguments=tc.arguments_raw,
                            ok=False,
                            validation_failed=True,
                            output="",
                            error=error_msg,
                            latency_ms=0.0,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps({"ok": False, "error": error_msg}),
                        }
                    )
                    continue

                result = await self.mcp_manager.call_tool(tc.name, args)
                trajectory.tool_calls.append(
                    ToolCallRecord(
                        turn=turn,
                        call_id=tc.id,
                        tool_name=tc.name,
                        server_name=result.server_name,
                        arguments=args,
                        raw_arguments=tc.arguments_raw,
                        ok=result.ok,
                        validation_failed=result.validation_failed,
                        output=result.content,
                        error=result.error,
                        latency_ms=result.latency_ms,
                    )
                )
                tool_payload = (
                    result.content
                    if result.ok
                    else json.dumps({"ok": False, "error": result.error or "Tool call failed."})
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_payload,
                    }
                )
        else:
            trajectory.finished = False
            trajectory.stopped_reason = "max_turns"

        if self.trajectory_logger is not None:
            saved_path = self.trajectory_logger.save(trajectory)
            trajectory.metadata["trajectory_path"] = str(saved_path)

        return trajectory
