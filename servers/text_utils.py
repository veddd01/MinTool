"""MCP server providing regex search, word counting, and case conversion."""

from __future__ import annotations

import re
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("text_utils", instructions="Regex search, word counting, and text case conversions.")

_MAX_PATTERN_LEN = 300


def _split_words(text: str) -> list[str]:
    """Split text into word tokens handling camelCase, snake_case, kebab-case, and whitespace."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [tok for tok in re.split(r"[\s_\-]+", spaced.strip()) if tok]


@mcp.tool()
def regex_search(text: str, pattern: str, max_matches: int = 50) -> dict[str, Any]:
    """Search text with a regular expression and return matched strings with span offsets."""
    if not pattern:
        raise ValueError("Pattern must not be empty.")
    if len(pattern) > _MAX_PATTERN_LEN:
        raise ValueError(f"Pattern exceeds maximum length of {_MAX_PATTERN_LEN} characters.")
    if max_matches < 1 or max_matches > 500:
        raise ValueError("max_matches must be between 1 and 500.")

    compiled = re.compile(pattern)
    matches: list[dict[str, Any]] = []
    truncated = False
    for match in compiled.finditer(text):
        if len(matches) >= max_matches:
            truncated = True
            break
        matches.append(
            {
                "match": match.group(0),
                "start": match.start(),
                "end": match.end(),
                "groups": list(match.groups()),
            }
        )
    return {"pattern": pattern, "count": len(matches), "truncated": truncated, "matches": matches}


@mcp.tool()
def word_count(text: str) -> dict[str, int]:
    """Count words, unique words, characters, and lines in the provided text."""
    words = re.findall(r"\b\w+\b", text)
    lines = text.splitlines() if text else []
    return {
        "words": len(words),
        "unique_words": len({w.lower() for w in words}),
        "chars": len(text),
        "chars_no_spaces": sum(1 for ch in text if not ch.isspace()),
        "lines": len(lines),
    }


@mcp.tool()
def convert_case(
    text: str,
    mode: Literal["lower", "upper", "title", "snake", "camel", "kebab"],
) -> dict[str, str]:
    """Convert text to lower, upper, title, snake_case, camelCase, or kebab-case."""
    if mode == "lower":
        result = text.lower()
    elif mode == "upper":
        result = text.upper()
    elif mode == "title":
        result = text.title()
    elif mode == "snake":
        result = "_".join(w.lower() for w in _split_words(text))
    elif mode == "kebab":
        result = "-".join(w.lower() for w in _split_words(text))
    elif mode == "camel":
        parts = _split_words(text)
        result = "" if not parts else parts[0].lower() + "".join(p.capitalize() for p in parts[1:])
    else:
        raise ValueError(f"Unsupported case mode: '{mode}'")
    return {"mode": mode, "result": result}


if __name__ == "__main__":
    mcp.run(transport="stdio")
