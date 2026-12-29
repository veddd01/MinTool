"""MCP tool schema conversion (to OpenAI function-calling format) and argument validation."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator, ValidationError


def extract_input_schema(tool: Any) -> dict[str, Any]:
    """Extract JSON schema from an MCP Tool object (supporting v2 input_schema and v1 inputSchema)."""
    schema = getattr(tool, "input_schema", None)
    if schema is None:
        schema = getattr(tool, "inputSchema", None)
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    return dict(schema)


def mcp_tool_to_openai(
    name: str,
    description: str | None,
    input_schema: dict[str, Any],
) -> dict[str, Any]:
    """Convert an MCP tool definition into OpenAI chat-completions function tool format."""
    parameters = dict(input_schema) if input_schema else {"type": "object", "properties": {}}
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (description or "").strip(),
            "parameters": parameters,
        },
    }


def validate_arguments(arguments: dict[str, Any], input_schema: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate tool call arguments against a JSON Schema.

    Returns (True, None) when valid, or (False, error_message) on mismatch.
    """
    if not isinstance(arguments, dict):
        return False, f"Tool arguments must be a JSON object, got {type(arguments).__name__}."
    if not input_schema:
        return True, None
    try:
        validator = Draft202012Validator(input_schema)
        validator.validate(arguments)
        return True, None
    except ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path)
        loc = f" at '{path}'" if path else ""
        return False, f"Invalid argument{loc}: {exc.message}"
