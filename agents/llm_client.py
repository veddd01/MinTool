"""Thin OpenAI-compatible async LLM client wrapper supporting tool calling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from configs.loader import ModelConfig


@dataclass
class NormalizedToolCall:
    id: str
    name: str
    arguments_raw: str


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[NormalizedToolCall] = field(default_factory=list)
    finish_reason: str | None = None

    def to_assistant_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_raw},
                }
                for tc in self.tool_calls
            ]
        return msg


class OpenAICompatLLMClient:
    """Async client targeting any OpenAI-compatible chat completions endpoint (vLLM, OpenRouter, etc.)."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.model = config.name
        self._client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.resolve_api_key(),
            timeout=config.timeout_seconds,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        if not self.model:
            raise ValueError(
                "Model name is not configured. Set MODEL_NAME in .env or model.name in configs/default.yaml."
            )
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        completion = await self._client.chat.completions.create(**kwargs)
        choice = completion.choices[0]
        message = choice.message

        parsed_calls: list[NormalizedToolCall] = []
        for tc in message.tool_calls or []:
            parsed_calls.append(
                NormalizedToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments_raw=tc.function.arguments or "{}",
                )
            )
        return LLMResponse(
            content=message.content,
            tool_calls=parsed_calls,
            finish_reason=choice.finish_reason,
        )
